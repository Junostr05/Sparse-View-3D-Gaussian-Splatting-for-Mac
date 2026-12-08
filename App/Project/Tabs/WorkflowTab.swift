import SwiftUI
import SplatCore
import SplatIO

/// The whole reconstruction in one place, in order: 1 capture, 2 poses, 3 point cloud, 4 Gaussian splat (optional).
/// Each step holds its own method choice, action, progress and result. The models every step can use (depth models,
/// the pose-free package, LingBot-Map) sit at the end under Models, in Expert mode or when a step needs them.
struct WorkflowTab: View {
    let document: Binding<ProjectDocument>
    let model: ProjectModel
    let pipeline: PipelineModel
    let mode: InspectorMode
    @AppStorage("inspector.depthModelExpanded") private var isDepthModelExpanded: Bool = false
    @AppStorage("inspector.poseFreeModelExpanded") private var isPoseFreeModelExpanded: Bool = false
    @AppStorage("inspector.lingBotModelExpanded") private var isLingBotModelExpanded: Bool = false

    var body: some View {
        let manifest: ProjectManifest = document.wrappedValue.contents.manifest
        // LingBot-Map is needed when it is the pose method, the point cloud source or the depth estimator.
        let usesLingBot: Bool = pipeline.poseMethodPreference == .lingBot
            || manifest.training.denseInit.source == .lingBot
            || manifest.training.depthPrior.estimator == .lingBot
        Form {
            CaptureTab(document: document, model: model, pipeline: pipeline, mode: mode)
            TrainTab(document: document, model: model, pipeline: pipeline, mode: mode)
            if mode == .expert || usesLingBot {
                LingBotModelSection(pipeline: pipeline, isExpanded: $isLingBotModelExpanded)
            }
            if mode == .expert {
                DepthModelSection(pipeline: pipeline,
                                  document: document,
                                  isTraining: model.isTraining,
                                  isExpanded: $isDepthModelExpanded)
                PoseFreeModelSection(pipeline: pipeline, isExpanded: $isPoseFreeModelExpanded)
            }
        }
        .formStyle(.grouped)
    }
}
