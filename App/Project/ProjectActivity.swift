import SwiftUI
import SplatCore
import SplatIO
import SplatTraining

/// What the project window is doing right now, for the toolbar and the viewport: one of the long steps (poses, point
/// cloud, training) with its status line and a way to stop it, or nothing.
struct ProjectActivity {
    let title: String
    let detail: String
    let systemImage: String
    let cancel: (() -> Void)?

    @MainActor
    static func current(model: ProjectModel, pipeline: PipelineModel) -> ProjectActivity? {
        if pipeline.isEstimating {
            return ProjectActivity(title: "Poses",
                                   detail: pipeline.estimationStatus ?? "Estimating poses\u{2026}",
                                   systemImage: "camera.viewfinder",
                                   cancel: { pipeline.cancelEstimation() })
        }
        if model.isBuildingCloud {
            return ProjectActivity(title: "Point cloud",
                                   detail: model.pointCloudStatus ?? "Generating\u{2026}",
                                   systemImage: "circle.grid.3x3",
                                   cancel: { model.cancelPointCloud() })
        }
        if model.isTraining {
            let detail: String
            if let progress = model.progress {
                var line: String = "Iteration \(progress.iteration.formatted()) of \(progress.totalIterations.formatted())"
                if let psnr = progress.psnr {
                    line += String(format: ", %.1f dB", psnr)
                }
                detail = line
            } else {
                detail = "Preparing depth and the starting cloud\u{2026}"
            }
            return ProjectActivity(title: "Gaussian splat", detail: detail, systemImage: "sparkles",
                                   cancel: { model.stop() })
        }
        return nil
    }

    /// The workflow step the project is at when nothing runs, for the toolbar.
    @MainActor
    static func stage(contents: ProjectContents, model: ProjectModel, pipeline: PipelineModel) -> String {
        let manifest: ProjectManifest = contents.manifest
        if manifest.imageFiles.isEmpty {
            return pipeline.hasCandidates ? "2 · Estimate the poses" : "1 · Add a capture"
        }
        if !manifest.checkpoints.isEmpty {
            return "4 · Gaussian splat ready"
        }
        if model.pointCloudSummary != nil {
            return "3 · Point cloud ready"
        }
        return "3 · Generate the point cloud"
    }
}

/// The toolbar's centre item: the running step with its status, or the step the project is at.
struct ProjectStatusView: View {
    let contents: ProjectContents
    let model: ProjectModel
    let pipeline: PipelineModel

    var body: some View {
        if let activity = ProjectActivity.current(model: model, pipeline: pipeline) {
            HStack(spacing: 6) {
                ProgressView()
                    .controlSize(.small)
                Text("\(activity.title): \(activity.detail)")
                    .monospacedDigit()
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
            .frame(maxWidth: 420)
            .accessibilityElement(children: .combine)
        } else {
            Text(ProjectActivity.stage(contents: contents, model: model, pipeline: pipeline))
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
    }
}

/// A floating capsule over the viewport while a long step runs: what is happening, and Stop. One glass container,
/// as the floating viewport controls are; the viewport under it stays content.
struct ActivityCapsule: View {
    let activity: ProjectActivity
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        GlassEffectContainer {
            HStack(spacing: 10) {
                Image(systemName: activity.systemImage)
                    .foregroundStyle(.primary)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 2) {
                    Text(activity.title)
                        .font(.headline)
                    Text(activity.detail)
                        .font(.callout)
                        .monospacedDigit()
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                if let cancel = activity.cancel {
                    Button("Stop", action: cancel)
                        .buttonStyle(.glass)
                        .help("Stop this step.")
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            .glassEffect(.regular, in: .capsule)
        }
        .transition(reduceMotion ? .opacity : .move(edge: .top).combined(with: .opacity))
        .accessibilityElement(children: .contain)
    }
}
