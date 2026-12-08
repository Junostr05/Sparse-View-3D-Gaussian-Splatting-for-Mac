import Foundation
import SplatCore
import SplatDepth
import Testing

@Suite struct DepthPreviewImageTests {
    @Test func nearIsBrightAndInvalidIsBlack() throws {
        // One row: depth 1 (near), 5 (far), 0 (invalid).
        let prior = DepthPrior(width: 3, height: 1, correlationTarget: [1, 5, 0], domain: .depth)
        let image = try #require(DepthPreviewImage.make(viewName: "v", prior: prior))
        #expect(image.width == 3)
        #expect(image.gray[0] > image.gray[1])
        #expect(image.gray[2] == 0)
    }

    @Test func inverseDepthKeepsNearBright() throws {
        // Inverse depth: large is near.
        let prior = DepthPrior(width: 2, height: 1, correlationTarget: [2, 0.5], domain: .inverseDepth)
        let image = try #require(DepthPreviewImage.make(viewName: "v", prior: prior))
        #expect(image.gray[0] > image.gray[1])
    }

    @Test func largeMapsAreScaledDown() throws {
        let prior = DepthPrior(width: 1280, height: 960, correlationTarget: [Float](repeating: 2, count: 1280 * 960),
                               domain: .depth)
        let image = try #require(DepthPreviewImage.make(viewName: "v", prior: prior, maxSide: 320))
        #expect(image.width <= 320)
        #expect(image.height <= 240)
        #expect(image.makeCGImage() != nil)
    }
}
