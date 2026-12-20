package com.overdrive.app.ui.widget

import android.os.Debug
import android.os.SystemClock
import android.util.Log

/** Logcat only. All fields are bounded local counters, categories or relative times. */
internal object LibraryLoadTrace {
    const val TAG = "LibraryLoadTrace"
    private const val MAX_RESULTS = 128
    private var nextView = 0
    private var emitted = 0

    fun create(): LibraryLoadObservation? {
        if (emitted >= MAX_RESULTS) return null
        val view = ++nextView
        return LibraryLoadObservation(SystemClock::elapsedRealtimeNanos, Debug::threadCpuTimeNanos) {
            if (emitted < MAX_RESULTS) {
                emitted++
                Log.i(TAG, "v=1 view=$view gen=${it.generation} attempt=${it.sequence} end=${it.end.name} " +
                    "view_age_us=${it.viewAgeUs} old=${bit(it.oldRows)} placeholder=${bit(it.placeholder)} " +
                    "fallback=${bit(it.fallback)} rows=${it.rows} show_us=${it.showUs} show_cpu_us=${it.showCpuUs} " +
                    "reply_us=${it.replyUs} fallback_reply_us=${it.fallbackReplyUs} submit_us=${it.submitUs} " +
                    "commit_us=${it.commitUs} retained_draw_us=${it.retainedDrawUs} first_draw_us=${it.firstDrawUs} " +
                    "end_us=${it.endUs} ui_cpu_us=${it.uiCpuUs}")
            }
        }
    }

    private fun bit(value: Boolean) = if (value) 1 else 0
}
