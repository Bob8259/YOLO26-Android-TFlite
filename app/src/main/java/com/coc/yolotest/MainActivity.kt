package com.coc.yolotest

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import com.coc.yolotest.ui.theme.YoloTestTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        
        var resultBitmap by mutableStateOf<Bitmap?>(null)
        var statusText by mutableStateOf("Initializing...")

        setContent {
            YoloTestTheme {
                Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
                    Box(modifier = Modifier.padding(innerPadding).fillMaxSize(), contentAlignment = Alignment.Center) {
                        if (resultBitmap != null) {
                            Image(
                                bitmap = resultBitmap!!.asImageBitmap(),
                                contentDescription = "Detected Image",
                                modifier = Modifier.fillMaxSize()
                            )
                        } else {
                            Text(text = statusText)
                        }
                    }
                }
            }
        }
        
        Thread {
            try {
                val detector = YoloDetector(this, "yolo26n_int8.tflite")
                
                val inputStream = assets.open("car.png")
                val originalBitmap = BitmapFactory.decodeStream(inputStream)
                
                val detections = detector.detect(originalBitmap)
                
                val mutableBitmap = originalBitmap.copy(Bitmap.Config.ARGB_8888, true)
                val canvas = Canvas(mutableBitmap)
                val paint = Paint().apply {
                    color = Color.GREEN
                    style = Paint.Style.STROKE
                    strokeWidth = 3f * resources.displayMetrics.density
                }
                
                if (detections.isEmpty()) {
                   statusText = "No detections found."
                } else {
                    for (detection in detections) {
                        val x1 = detection.boundingBox.left * originalBitmap.width
                        val y1 = detection.boundingBox.top * originalBitmap.height
                        val x2 = detection.boundingBox.right * originalBitmap.width
                        val y2 = detection.boundingBox.bottom * originalBitmap.height
                        
                        canvas.drawRect(x1, y1, x2, y2, paint)
                    }
                    resultBitmap = mutableBitmap
                }
            } catch (e: Exception) {
                e.printStackTrace()
                statusText = "Error: ${e.message}"
            }
        }.start()
    }
}