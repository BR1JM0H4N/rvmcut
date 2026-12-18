package com.brijmohan.rvmcut

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.brijmohan.rvmcut.ui.RVMcutApp
import com.brijmohan.rvmcut.ui.RVMcutTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContent {
            RVMcutTheme { RVMcutApp() }
        }
    }
}
