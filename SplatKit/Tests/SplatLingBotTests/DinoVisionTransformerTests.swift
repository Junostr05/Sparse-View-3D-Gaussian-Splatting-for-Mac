import MLX
import MLXNN
import SplatLingBot
import Testing

@Suite struct DinoVisionTransformerTests {
    @Test(arguments: ParityStream.allCases)
    func dinoVitMatchesPythonOnSquareAndInterpolatedGrids(stream: ParityStream) throws {
        try Device.withDefaultDevice(stream.device) {
            let fixture = try LeafFixtures.load("dino_vit")
            let model = DinoVisionTransformer(
                imgSize: 32, patchSize: 8, inChans: 3, embedDim: 64, depth: 2, numHeads: 4,
                mlpRatio: 4.0, initValues: 1.0, numRegisterTokens: 2, qkNorm: false)
            try model.update(parameters: LeafFixtures.parameters(from: fixture), verify: .all)

            for name in ["hw32", "hw48", "h32w48"] {
                let features = model(fixture["input.\(name)"]!)

                let patchDiff: Float = LeafFixtures.maxAbsDiff(features.xNormPatchtokens, fixture["output.patch_\(name)"]!)
                LeafFixtures.report("\(stream) dino_vit.patch_\(name)", patchDiff)
                #expect(patchDiff < stream.tolerance)

                let clsDiff: Float = LeafFixtures.maxAbsDiff(features.xNormClstoken, fixture["output.cls_\(name)"]!)
                LeafFixtures.report("\(stream) dino_vit.cls_\(name)", clsDiff)
                #expect(clsDiff < stream.tolerance)

                guard let registers = features.xNormRegtokens else {
                    Issue.record("register tokens missing for \(name)")
                    continue
                }
                let regDiff: Float = LeafFixtures.maxAbsDiff(registers, fixture["output.reg_\(name)"]!)
                LeafFixtures.report("\(stream) dino_vit.reg_\(name)", regDiff)
                #expect(regDiff < stream.tolerance)

                let prenormDiff: Float = LeafFixtures.maxAbsDiff(features.xPrenorm, fixture["output.prenorm_\(name)"]!)
                LeafFixtures.report("\(stream) dino_vit.prenorm_\(name)", prenormDiff)
                #expect(prenormDiff < stream.tolerance)
            }
        }
    }
}
