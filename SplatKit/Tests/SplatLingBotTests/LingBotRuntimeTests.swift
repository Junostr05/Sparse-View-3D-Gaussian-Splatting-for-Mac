import Testing
import SplatLingBot

@Suite struct LingBotRuntimeTests {
    @Test func mlxEvaluatesOnThisMachine() {
        #expect(LingBotRuntime.smokeSumOfSquares() == 14)
    }
}
