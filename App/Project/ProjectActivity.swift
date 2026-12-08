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
        .padding(.horizontal, 12)
        .transition(reduceMotion ? .opacity : .move(edge: .top).combined(with: .opacity))
        .accessibilityElement(children: .contain)
    }
}

/// The next workflow step over the viewport while nothing runs: after the poses, generate the point cloud (or go
/// straight to training); after the point cloud, train the splat. Gone once a splat is trained, or when dismissed.
struct NextStepCapsule: View {
    let contents: ProjectContents
    let model: ProjectModel
    let actions: ProjectActions
    let onDismiss: () -> Void

    var body: some View {
        let hasPointCloud: Bool = model.pointCloudSummary != nil
        GlassEffectContainer {
            // Narrow viewports drop the sentence first, then the title: the buttons always fit on one line.
            ViewThatFits(in: .horizontal) {
                content(hasPointCloud: hasPointCloud, showsTitle: true, showsSentence: true)
                content(hasPointCloud: hasPointCloud, showsTitle: true, showsSentence: false)
                content(hasPointCloud: hasPointCloud, showsTitle: false, showsSentence: false)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .glassEffect(.regular, in: .capsule)
        }
        .padding(.horizontal, 12)
        .accessibilityElement(children: .contain)
    }

    private func content(hasPointCloud: Bool, showsTitle: Bool, showsSentence: Bool) -> some View {
        HStack(spacing: 10) {
            if showsTitle {
                VStack(alignment: .leading, spacing: 2) {
                    Text(hasPointCloud ? "Point cloud ready" : "Poses ready")
                        .font(.headline)
                    if showsSentence {
                        Text(hasPointCloud ? "Train a Gaussian splat for a photoreal scene." : "Build the point cloud, or train right away.")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                }
                .fixedSize()
            }
            if !hasPointCloud {
                Button("Generate Point Cloud", action: actions.generatePointCloud)
                    .buttonStyle(.glassProminent)
                    .disabled(!actions.canGeneratePointCloud)
                    .fixedSize()
            }
            Button("Train Splat", action: actions.train)
                .buttonStyle(hasPointCloud ? AnyPrimitiveButtonStyle(.glassProminent) : AnyPrimitiveButtonStyle(.glass))
                .disabled(!actions.canTrain)
                .fixedSize()
            Button {
                onDismiss()
            } label: {
                Image(systemName: "xmark")
            }
            .buttonStyle(.plain)
            .foregroundStyle(.secondary)
            .accessibilityLabel("Hide the next step")
            .help("Hide this hint. The steps stay in the Workflow tab and the Project menu.")
        }
        .fixedSize()
    }

    /// Shown when the project has poses and no trained splat, and nothing runs.
    @MainActor
    static func applies(contents: ProjectContents, model: ProjectModel, pipeline: PipelineModel) -> Bool {
        !contents.manifest.imageFiles.isEmpty
            && contents.manifest.checkpoints.isEmpty
            && ProjectActivity.current(model: model, pipeline: pipeline) == nil
            && model.viewer?.isFlying != true
    }
}

/// Type-erased primitive button style, to pick glass or prominent glass at run time.
struct AnyPrimitiveButtonStyle: PrimitiveButtonStyle {
    private let make: (Configuration) -> AnyView

    init<Style: PrimitiveButtonStyle>(_ style: Style) {
        make = { configuration in AnyView(Button(configuration).buttonStyle(style)) }
    }

    func makeBody(configuration: Configuration) -> some View {
        make(configuration)
    }
}
