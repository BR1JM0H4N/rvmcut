package com.brijmohan.rvmcut.engine

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.io.FileNotFoundException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import kotlin.math.min

/**
 * Robust Video Matting (MobileNetV3, fp16 .tflite) as a stateful, frame-by-frame matter.
 *
 * The model is recurrent: four hidden-state tensors are fed back in every frame, which is what
 * gives it stable edges over time. Call [reset] when starting a new clip (or an unrelated frame).
 *
 * Tensors are identified by SHAPE, not by name, so the exact tflite export does not matter:
 *   input  [1,h,w,3]        -> image            output [1,h,w,1] -> alpha ("pha")
 *   input  [1,h/2,w/2,16]   -> state 1          output [1,h/2,w/2,16] -> state 1 ... (channels 16/20/40/64)
 *
 * The GPU delegate must always be used from the thread that created it, so all interpreter work is
 * funnelled through one dedicated thread. Falls back to the CPU if the GPU path fails.
 */
class RvmSegmenter(
    private val context: Context,
    private val modelAsset: String = DEFAULT_MODEL
) {
    companion object {
        const val DEFAULT_MODEL = "rvm_mobilenetv3_256x256_fp16.tflite"
        private val STATE_CH = intArrayOf(16, 20, 40, 64)
    }

    private val exec = Executors.newSingleThreadExecutor { r -> Thread(r, "rvm").apply { isDaemon = true } }

    private fun <T> onThread(block: () -> T): T {
        try {
            return exec.submit(Callable { block() }).get()
        } catch (e: ExecutionException) {
            throw (e.cause ?: e)
        }
    }

    private var interp: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null
    private var modelBuf: MappedByteBuffer? = null

    var usingGpu: Boolean = false
        private set
    var w: Int = 0
        private set
    var h: Int = 0
        private set

    private var nInputs = 0
    private var srcIn = -1
    private var phaOut = -1
    private val stIdxIn = IntArray(4) { -1 }
    private val stIdxOut = IntArray(4) { -1 }
    private lateinit var srcBuf: ByteBuffer
    private lateinit var phaBuf: ByteBuffer
    private lateinit var stIn: Array<ByteBuffer>
    private lateinit var stOut: Array<ByteBuffer>

    init {
        onThread { build(true) }
    }

    private fun alloc(floats: Int): ByteBuffer =
        ByteBuffer.allocateDirect(floats * 4).order(ByteOrder.nativeOrder())

    private fun loadModel(): MappedByteBuffer {
        try {
            val fd = context.assets.openFd(modelAsset)
            return FileInputStream(fd.fileDescriptor).use { fis ->
                fis.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
            }
        } catch (e: FileNotFoundException) {
            throw IllegalStateException(
                "Model file missing. Put $modelAsset in app/src/main/assets/ and rebuild."
            )
        }
    }

    private fun build(useGpu: Boolean) {
        release()
        val mm = modelBuf ?: loadModel().also { modelBuf = it }
        val opts = Interpreter.Options()
        var delegate: GpuDelegate? = null
        if (useGpu) {
            try {
                val cl = CompatibilityList()
                try {
                    if (cl.isDelegateSupportedOnThisDevice) {
                        delegate = GpuDelegate(cl.bestOptionsForThisDevice)
                        opts.addDelegate(delegate)
                    }
                } finally {
                    runCatching { cl.close() }
                }
            } catch (_: Throwable) {
                runCatching { delegate?.close() }
                delegate = null
            }
        }
        if (delegate == null) opts.setNumThreads(4)

        val ip = try {
            Interpreter(mm, opts)
        } catch (e: Throwable) {
            runCatching { delegate?.close() }
            if (useGpu) { build(false); return }
            throw e
        }

        // ---- map tensors by shape ----
        var sIn = -1
        var pOut = -1
        val inS = IntArray(4) { -1 }
        val outS = IntArray(4) { -1 }
        var mh = 0
        var mw = 0
        val desc = StringBuilder()
        for (i in 0 until ip.inputTensorCount) {
            val s = ip.getInputTensor(i).shape()
            desc.append(" in$i=").append(s.joinToString("x"))
            if (s.size != 4) continue
            if (s[3] == 3) { sIn = i; mh = s[1]; mw = s[2] }
            else { val k = STATE_CH.indexOf(s[3]); if (k >= 0) inS[k] = i }
        }
        for (i in 0 until ip.outputTensorCount) {
            val s = ip.getOutputTensor(i).shape()
            desc.append(" out$i=").append(s.joinToString("x"))
            if (s.size != 4) continue
            if (s[3] == 1) pOut = i
            else { val k = STATE_CH.indexOf(s[3]); if (k >= 0) outS[k] = i }
        }
        if (sIn < 0 || pOut < 0 || inS.any { it < 0 } || outS.any { it < 0 }) {
            ip.close()
            runCatching { delegate?.close() }
            throw IllegalStateException("Unexpected model layout (expected RVM NHWC):$desc")
        }

        interp = ip
        gpuDelegate = delegate
        usingGpu = delegate != null
        nInputs = ip.inputTensorCount
        srcIn = sIn
        phaOut = pOut
        for (k in 0 until 4) { stIdxIn[k] = inS[k]; stIdxOut[k] = outS[k] }
        w = mw
        h = mh
        srcBuf = alloc(mw * mh * 3)
        phaBuf = alloc(mw * mh)
        stIn = Array(4) { k -> alloc(ip.getInputTensor(inS[k]).shape().fold(1) { a, b -> a * b }) }
        stOut = Array(4) { k -> alloc(ip.getOutputTensor(outS[k]).shape().fold(1) { a, b -> a * b }) }
    }

    private fun release() {
        runCatching { interp?.close() }
        runCatching { gpuDelegate?.close() }
        interp = null
        gpuDelegate = null
    }

    private fun zero(b: ByteBuffer) {
        b.rewind()
        val z = ByteArray(8192)
        var left = b.capacity()
        while (left > 0) {
            val n = min(left, z.size)
            b.put(z, 0, n)
            left -= n
        }
        b.rewind()
    }

    private fun zeroStates() {
        for (b in stIn) zero(b)
        for (b in stOut) zero(b)
    }

    /** Forget all temporal memory (new clip / unrelated frame). */
    fun reset() {
        onThread { zeroStates() }
    }

    private fun invoke(ip: Interpreter) {
        val inputs = Array<Any>(nInputs) { srcBuf }
        inputs[srcIn] = srcBuf
        for (k in 0 until 4) inputs[stIdxIn[k]] = stIn[k]
        val outputs = HashMap<Int, Any>()
        outputs[phaOut] = phaBuf
        for (k in 0 until 4) outputs[stIdxOut[k]] = stOut[k]
        srcBuf.rewind(); phaBuf.rewind()
        for (b in stIn) b.rewind()
        for (b in stOut) b.rewind()
        ip.runForMultipleInputsOutputs(inputs, outputs)
        // this frame's output state becomes the next frame's input state
        for (k in 0 until 4) { val t = stIn[k]; stIn[k] = stOut[k]; stOut[k] = t }
    }

    /**
     * @param rgb  w*h*3 floats in 0..1 (R,G,B interleaved, row-major, top row first)
     * @param out  w*h alpha values in 0..1
     */
    fun run(rgb: FloatArray, out: FloatArray) {
        onThread {
            val n = w * h
            srcBuf.rewind()
            srcBuf.asFloatBuffer().put(rgb, 0, n * 3)
            srcBuf.rewind()
            try {
                invoke(interp ?: throw IllegalStateException("Segmenter is closed"))
            } catch (e: Throwable) {
                if (!usingGpu) throw e
                build(false)           // GPU path failed: continue on the CPU
                zeroStates()
                srcBuf.rewind()
                srcBuf.asFloatBuffer().put(rgb, 0, n * 3)
                srcBuf.rewind()
                invoke(interp!!)
            }
            phaBuf.rewind()
            phaBuf.asFloatBuffer().get(out, 0, n)
            for (i in 0 until n) {
                val v = out[i]
                out[i] = if (v < 0f) 0f else if (v > 1f) 1f else v
            }
        }
    }

    /** Resize a bitmap to the model size (stepwise halving, so big frames don't alias) -> RGB floats. */
    fun bitmapToRgb(src: Bitmap, rgb: FloatArray) {
        var cur = src
        while (cur.width >= w * 2 && cur.height >= h * 2) {
            val nb = Bitmap.createScaledBitmap(cur, cur.width / 2, cur.height / 2, true)
            if (cur !== src) cur.recycle()
            cur = nb
        }
        if (cur.width != w || cur.height != h) {
            val nb = Bitmap.createScaledBitmap(cur, w, h, true)
            if (cur !== src) cur.recycle()
            cur = nb
        }
        val px = IntArray(w * h)
        cur.getPixels(px, 0, w, 0, 0, w, h)
        if (cur !== src) cur.recycle()
        var o = 0
        for (c in px) {
            rgb[o++] = ((c shr 16) and 0xFF) / 255f
            rgb[o++] = ((c shr 8) and 0xFF) / 255f
            rgb[o++] = (c and 0xFF) / 255f
        }
    }

    fun close() {
        runCatching { onThread { release() } }
        exec.shutdown()
    }
}

/**
 * Samples a decoded YUV420 frame (limited range) straight to a small upright RGB float image,
 * applying the same rotation mapping the exporter uses. 2x2 taps per output pixel avoid aliasing.
 *
 * @param rc  [sx0, sxx, sxy, sy0, syx, syy]: upright (ux,uy) -> decoded (sx,sy)
 */
class YuvSampler(
    private val mw: Int, private val mh: Int,
    rw: Int, rh: Int,
    private val rc: IntArray, bt601: Boolean
) {
    private val taps = 2
    private val uxT = IntArray(mw * taps)
    private val uyT = IntArray(mh * taps)
    private val kr = if (bt601) 1.596027f else 1.792741f
    private val kgu = if (bt601) 0.391762f else 0.213249f
    private val kgv = if (bt601) 0.812968f else 0.532909f
    private val kb = if (bt601) 2.017232f else 2.112402f

    init {
        for (x in 0 until mw) for (i in 0 until taps) {
            uxT[x * taps + i] = min(rw - 1, ((x + (i + 0.5f) / taps) * rw / mw).toInt())
        }
        for (y in 0 until mh) for (j in 0 until taps) {
            uyT[y * taps + j] = min(rh - 1, ((y + (j + 0.5f) / taps) * rh / mh).toInt())
        }
    }

    fun fill(
        sY: ByteArray, yrs: Int, yps: Int,
        sU: ByteArray, urs: Int, ups: Int,
        sV: ByteArray, vrs: Int, vps: Int,
        out: FloatArray
    ) {
        val sx0 = rc[0]; val sxx = rc[1]; val sxy = rc[2]
        val sy0 = rc[3]; val syx = rc[4]; val syy = rc[5]
        val inv = 1f / (taps * taps * 255f)
        var o = 0
        for (my in 0 until mh) {
            for (mx in 0 until mw) {
                var r = 0f; var g = 0f; var b = 0f
                for (j in 0 until taps) {
                    val uy = uyT[my * taps + j]
                    for (i in 0 until taps) {
                        val ux = uxT[mx * taps + i]
                        val sx = sx0 + sxx * ux + sxy * uy
                        val sy = sy0 + syx * ux + syy * uy
                        val yy = ((sY[sy * yrs + sx * yps].toInt() and 0xFF) - 16) * 1.164383f
                        val ci = (sy shr 1) * urs + (sx shr 1) * ups
                        val u = (sU[ci].toInt() and 0xFF) - 128
                        val v = (sV[(sy shr 1) * vrs + (sx shr 1) * vps].toInt() and 0xFF) - 128
                        r += yy + kr * v
                        g += yy - kgu * u - kgv * v
                        b += yy + kb * u
                    }
                }
                out[o++] = (r * inv).coerceIn(0f, 1f)
                out[o++] = (g * inv).coerceIn(0f, 1f)
                out[o++] = (b * inv).coerceIn(0f, 1f)
            }
        }
    }
}
