package com.overdrive.app.ui.widget

import android.content.Context
import android.graphics.Canvas
import android.graphics.Rect
import android.util.AttributeSet
import android.view.View
import androidx.recyclerview.widget.RecyclerView
import com.overdrive.app.BuildConfig

/** Observes natural draws of populated rows for an opt-in library measurement. */
class RecordingLibraryList @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null, defStyleAttr: Int = androidx.recyclerview.R.attr.recyclerViewStyle
) : RecyclerView(context, attrs, defStyleAttr) {
    internal var wantsRowDraw: (() -> Boolean)? = null
    internal var onRowDraw: ((ViewHolder) -> Unit)? = null
    private val rowVisibleBounds = if (BuildConfig.LIBRARY_LOAD_TRACE) Rect() else null

    override fun drawChild(canvas: Canvas, child: View, drawingTime: Long): Boolean {
        val more = super.drawChild(canvas, child, drawingTime)
        if (BuildConfig.LIBRARY_LOAD_TRACE && wantsRowDraw?.invoke() == true &&
            child.parent === this && child.isShown && child.windowVisibility == View.VISIBLE &&
            child.alpha > 0f && child.getLocalVisibleRect(checkNotNull(rowVisibleBounds))) {
            onRowDraw?.invoke(getChildViewHolder(child))
        }
        return more
    }
}
