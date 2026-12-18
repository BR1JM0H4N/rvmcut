# Default optimize rules are applied from the Android Gradle plugin.
-dontwarn javax.annotation.**
-dontwarn com.google.errorprone.annotations.**

# TensorFlow Lite (+ GPU delegate)
-keep class org.tensorflow.lite.** { *; }
-dontwarn org.tensorflow.lite.gpu.GpuDelegateFactory$Options$GpuBackend
-dontwarn org.tensorflow.lite.gpu.GpuDelegateFactory$Options
