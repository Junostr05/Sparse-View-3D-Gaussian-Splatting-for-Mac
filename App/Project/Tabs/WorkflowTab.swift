import AppKit
import SwiftUI
import SplatCore
import SplatIO

/// The whole reconstruction in one place, in order: 1 capture, 2 poses, 3 point cloud, 4 Gaussian splat (optional).
/// Each step holds its own method choice, action, progress and result. Models are managed in Settings › Models;
/// a step that needs a missing model says so and links there.
struct WorkflowTab: View {
    let document: Binding<ProjectDocument>
    let model: ProjectModel
    let pipeline: PipelineModel
    let mode: InspectorMode

    var body: some View {
        Form {
            CaptureTab(document: document, model: model, pipeline: pipeline, mode: mode)
            TrainTab(document: document, model: model, pipeline: pipeline, mode: mode)
        }
        .formStyle(.grouped)
        .task {
            // Models change in Settings, another window. Re-read their state whenever a window becomes key.
            await refreshModels()
            for await _ in NotificationCenter.default.notifications(named: NSWindow.didBecomeKeyNotification) {
                await refreshModels()
            }
        }
    }

    private func refreshModels() async {
        pipeline.refreshLingBot()
        await pipeline.refreshDA3Package()
        await pipeline.refreshDepthStatus()
    }
}
