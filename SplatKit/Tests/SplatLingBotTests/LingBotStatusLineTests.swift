import Foundation
import Testing
@testable import SplatLingBot

@Suite struct LingBotStatusLineTests {
    @Test func showsFramesOverAllWindowsAndTheRemainingTime() {
        // 60 of 240 frames in 120 s: 2 s per frame, 180 frames left, 6 minutes.
        let line: String = LingBotPoseProvider.statusLine(done: 60, total: 240, window: 3, windows: 8, elapsed: 120)
        #expect(line == "LingBot-Map: 60 of 240 frames, window 3 of 8, about 6 min left")
    }

    @Test func leavesOutTheTimeUntilAFewFramesAreDone() {
        let line: String = LingBotPoseProvider.statusLine(done: 2, total: 32, window: 1, windows: 1, elapsed: 5)
        #expect(line == "LingBot-Map: 2 of 32 frames")
    }

    @Test func saysUnderAMinuteNearTheEnd() {
        let line: String = LingBotPoseProvider.statusLine(done: 30, total: 32, window: 1, windows: 1, elapsed: 30)
        #expect(line == "LingBot-Map: 30 of 32 frames, under a minute left")
    }
}
