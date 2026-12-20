package com.overdrive.app.ui.widget

import com.overdrive.app.ui.widget.LibraryLoadObservation.End
import org.junit.Test

class LibraryLoadObservationTest {
    private class Fixture {
        var t = 0L
        var cpu = 0L
        val records = mutableListOf<LibraryLoadObservation.Result>()
        val observer = LibraryLoadObservation({ t }, { cpu }, records::add)
        fun tick(us: Long = 100) { t += us * 1000; cpu += us * 200 }
    }

    @Test
    fun firstDrawRequiresCommittedMatchingRowInThisGeneration() {
        val first = Fixture()
        first.tick()
        with(first.observer) {
            val token = start(4, false)
            first.tick(); shown(token, true)
            first.tick(); reply(token, 4, first.t)
            first.tick(); submit(token, 4, 2)
            draw(4, true)
            check(first.records.isEmpty() && !wantsDraw(4))
            first.tick(); commit(token, 4)
            check(wantsDraw(4) && !wantsDraw(5))
            draw(4, false); draw(5, true)
            check(first.records.isEmpty())
            first.tick(); draw(4, true); draw(4, true)
            check(!wantsDraw(4))
        }
        with(first.records.single()) {
            check(end == End.DRAW && generation == 4 && sequence == 1 && rows == 2)
            check(viewAgeUs == 100L && placeholder && !oldRows && !fallback && retainedDrawUs == -1L)
            check(showUs == 100L && showCpuUs == 20L && replyUs == 200L && submitUs == 300L)
            check(commitUs == 400L && firstDrawUs == 500L && endUs == 500L && uiCpuUs == 100L)
        }
    }

    @Test
    fun retainedDrawDoesNotCompleteRefresh() {
        val refresh = Fixture()
        with(refresh.observer) {
            val token = start(6, true)
            shown(token, false)
            check(wantsDraw(6)); draw(6, false); check(wantsDraw(6))
            refresh.tick(); draw(6, true)
            draw(6, true); check(!wantsDraw(6))
            refresh.tick(); reply(token, 6, refresh.t)
            submit(token, 6, 3); draw(6, true)
            refresh.tick(); commit(token, 6)
            commit(token, 6)
            check(refresh.records.isEmpty())
            refresh.tick(); draw(6, true)
        }
        with(refresh.records.single()) {
            check(oldRows && !placeholder && retainedDrawUs == 100L && commitUs == 300L && firstDrawUs == 400L)
        }
    }

    @Test
    fun retryRejectsEarlierRepliesAndTracksFallbackToEmpty() {
        val retry = Fixture()
        with(retry.observer) {
            val warming = start(9, false)
            shown(warming, true)
            retry.tick(); reply(warming, 9, retry.t); finish(warming, 9, End.WARMING)
            retry.tick(2_000_000L)
            val newer = start(9, false)
            reply(warming, 9, retry.t); commit(warming, 9); finish(warming, 9, End.ERROR)
            check(retry.records.size == 1 && retry.records.first().end == End.WARMING)
            shown(newer, true); startFallback(newer, 9)
            retry.tick(); reply(newer, 9, retry.t)
            retry.tick(); reply(newer, 9, retry.t, fallback = true)
            submit(newer, 9, 0); retry.tick(); commit(newer, 9); draw(9, true)
        }
        with(retry.records.last()) {
            check(end == End.EMPTY && fallback && sequence == 2 && generation == 9)
            check(replyUs == 100L && fallbackReplyUs == 200L && commitUs == 300L && firstDrawUs == -1L)
        }
    }

    @Test
    fun pendingRowsNeverCountAfterResetOrDestroy() {
        val leaving = Fixture()
        with(leaving.observer) {
            val stale = start(10, true)
            shown(stale, false)
            leaving.tick(); reply(stale, 10, leaving.t); submit(stale, 10, 4); commit(stale, 10)
            leaving.tick(); close(End.RESET)
            val replacement = start(11, false)
            val next = start(11, false)
            commit(stale, 11); finish(replacement, 11, End.ERROR); reply(stale, 10, leaving.t)
            leaving.tick(); reply(next, 11, leaving.t); submit(next, 11, 1); commit(next, 11)
            close(End.DESTROYED)
            close(End.DESTROYED); draw(11, true); commit(next, 11)
        }
        check(leaving.records.map { it.end } == listOf(End.RESET, End.REPLACED, End.DESTROYED))
        check(leaving.records.all { it.firstDrawUs == -1L })
        check(leaving.records.first().commitUs == 100L && leaving.records.last().commitUs == 100L)
    }

    @Test
    fun unrelatedSubmissionRetiresUncommittedAttempt() {
        val superseded = Fixture()
        with(superseded.observer) {
            val token = start(12, false)
            submit(token, 12, 1)
            submit(null, 12, 5)
            commit(token, 12); draw(12, true)
        }
        check(superseded.records.single().end == End.REPLACED)
        check(superseded.records.single().commitUs == -1L)
    }
}
