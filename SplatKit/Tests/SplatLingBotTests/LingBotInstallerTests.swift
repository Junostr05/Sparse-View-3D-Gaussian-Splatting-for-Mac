import Foundation
import Testing
@testable import SplatLingBot

@Suite struct LingBotInstallerTests {
    static func makeFile(_ bytes: [UInt8]) throws -> URL {
        let url: URL = FileManager.default.temporaryDirectory
            .appendingPathComponent("installer-\(UUID().uuidString).bin")
        try Data(bytes).write(to: url)
        return url
    }

    @Test func sha256MatchesTheKnownDigestOfABC() throws {
        let url: URL = try Self.makeFile(Array("abc".utf8))
        defer {
            try? FileManager.default.removeItem(at: url)
        }
        #expect(try LingBotInstaller.sha256(of: url)
            == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    }

    @Test func verifyRejectsAFileOfTheWrongSizeAndRemovesIt() throws {
        let url: URL = try Self.makeFile(Array("short".utf8))
        #expect(throws: LingBotInstaller.InstallError.sizeMismatch(5)) {
            try LingBotInstaller.verify(url)
        }
        #expect(FileManager.default.fileExists(atPath: url.path) == false)
    }

    @Test func publishedSizeAndChecksumAreThoseOfTheRepository() {
        #expect(LingBotInstaller.expectedBytes == 4_632_303_465)
        #expect(LingBotInstaller.expectedSHA256 == "832bc82cbae0bc9bbe946ef5ee1f7226abd8c0e183ccf8beddbb3d133576f409")
        #expect(LingBotInstaller.checkpointURL.absoluteString
            == "https://huggingface.co/robbyant/lingbot-map/resolve/main/lingbot-map-long.pt")
    }
}
