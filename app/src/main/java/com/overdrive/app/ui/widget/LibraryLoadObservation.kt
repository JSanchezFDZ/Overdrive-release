package com.overdrive.app.ui.widget

/** Main-thread timing of one library request. A retry in the same generation gets a new attempt. */
internal class LibraryLoadObservation(
    private val now: () -> Long,
    private val cpuNow: () -> Long,
    private val emit: (Result) -> Unit
) {
    enum class End { DRAW, EMPTY, WARMING, INDEX_DOWN, ERROR, RESET, REPLACED, DESTROYED }

    internal data class Result(
        val generation: Int,
        val sequence: Int,
        val end: End,
        val viewAgeUs: Long,
        val oldRows: Boolean,
        val placeholder: Boolean,
        val fallback: Boolean,
        val rows: Int,
        val showUs: Long,
        val showCpuUs: Long,
        val replyUs: Long,
        val fallbackReplyUs: Long,
        val submitUs: Long,
        val commitUs: Long,
        val retainedDrawUs: Long,
        val firstDrawUs: Long,
        val endUs: Long,
        val uiCpuUs: Long
    )

    internal class Attempt(
        val generation: Int,
        val sequence: Int,
        val started: Long,
        val cpuStarted: Long,
        val oldRows: Boolean
    ) {
        var placeholder = false
        var fallback = false
        var rows = -1
        var shownAt = -1L
        var showCpu = -1L
        var repliedAt = -1L
        var fallbackRepliedAt = -1L
        var submittedAt = -1L
        var committedAt = -1L
        var retainedAt = -1L
    }

    private val createdAt = now()
    private var sequence = 0
    private var active: Attempt? = null

    fun start(generation: Int, oldRows: Boolean): Attempt {
        close(End.REPLACED)
        return Attempt(generation, ++sequence, now(), cpuNow(), oldRows).also { active = it }
    }

    fun shown(attempt: Attempt, placeholder: Boolean) {
        if (active !== attempt) return
        attempt.shownAt = now()
        attempt.showCpu = cpuNow() - attempt.cpuStarted
        attempt.placeholder = placeholder
    }

    fun reply(attempt: Attempt?, generation: Int, replyAt: Long, fallback: Boolean = false) {
        val current = current(attempt, generation) ?: return
        if (fallback) current.fallbackRepliedAt = replyAt else current.repliedAt = replyAt
    }

    fun startFallback(attempt: Attempt?, generation: Int) {
        current(attempt, generation)?.fallback = true
    }

    fun submit(attempt: Attempt?, generation: Int, rows: Int) {
        val current = current(attempt, generation)
        if (current == null) {
            close(End.REPLACED)
            return
        }
        current.rows = rows
        current.submittedAt = now()
    }

    fun commit(attempt: Attempt?, generation: Int) {
        val current = current(attempt, generation) ?: return
        if (current.submittedAt < 0 || current.committedAt >= 0) return
        current.committedAt = now()
        if (current.rows == 0) close(End.EMPTY)
    }

    fun wantsDraw(generation: Int): Boolean {
        val current = active?.takeIf { it.generation == generation } ?: return false
        return current.committedAt >= 0 || (current.oldRows && current.retainedAt < 0)
    }

    fun draw(generation: Int, rowMatches: Boolean) {
        val current = active?.takeIf { it.generation == generation } ?: return
        if (!rowMatches) return
        if (current.committedAt >= 0) {
            close(End.DRAW)
        } else if (current.oldRows && current.retainedAt < 0) {
            current.retainedAt = now()
        }
    }

    fun finish(attempt: Attempt?, generation: Int, end: End) {
        if (current(attempt, generation) != null) close(end)
    }

    fun close(end: End) {
        val current = active ?: return
        active = null
        val finished = now()
        fun elapsed(time: Long) = if (time < 0) -1 else (time - current.started) / 1000
        emit(Result(current.generation, current.sequence, end, (current.started - createdAt) / 1000,
            current.oldRows, current.placeholder, current.fallback, current.rows,
            elapsed(current.shownAt), if (current.showCpu < 0) -1 else current.showCpu / 1000,
            elapsed(current.repliedAt), elapsed(current.fallbackRepliedAt), elapsed(current.submittedAt),
            elapsed(current.committedAt), elapsed(current.retainedAt),
            if (end == End.DRAW) elapsed(finished) else -1, elapsed(finished),
            (cpuNow() - current.cpuStarted) / 1000))
    }

    private fun current(attempt: Attempt?, generation: Int): Attempt? =
        active?.takeIf { it === attempt && it.generation == generation }
}
