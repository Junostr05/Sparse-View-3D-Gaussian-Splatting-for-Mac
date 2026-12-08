import SwiftUI
import SplatCore
import SplatDepth
import SplatTraining

/// The Training section of the project inspector: the preset, the primary action and the run's progress.
/// Basic mode shows the preset, the action and the essential progress rows. Expert mode adds the full
/// progress rows and the Continue Options. Both modes share this section, so a run is controlled the same way.
struct TrainingSection: View {
    let document: Binding<ProjectDocument>
    let model: ProjectModel
    let pipeline: PipelineModel
    let mode: InspectorMode

    var body: some View {
        Group {
            pointCloudSection
            Section {
            presetPicker
            resolutionControl
            focusControl
            trainingControls
            if model.isTraining {
                depthPreviewRow
            }
            if model.isContinuing {
                LabeledContent("Round", value: "\(model.round)")
                LabeledContent("Total iterations", value: model.totalIterations.formatted())
            }
            if let progress = model.progress {
                progressRows(progress)
            }
            // The live charts and figures; hidden until a run has produced history.
            TrainingDashboardView(model: model)
            } header: {
                Text("4 · Gaussian Splat")
            }
        }
    }

    /// The last depth map computed, shown until the next one replaces it. Content, not chrome: no glass.
    @ViewBuilder
    private var depthPreviewRow: some View {
        if let preview = model.depthPreview, let image = preview.makeCGImage() {
            VStack(alignment: .leading, spacing: 4) {
                Image(decorative: image, scale: 1)
                    .resizable()
                    .interpolation(.medium)
                    .aspectRatio(contentMode: .fit)
                    .frame(maxWidth: .infinity, maxHeight: 180)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                Text("Depth of \(preview.viewName). Near is bright.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel("Depth map of \(preview.viewName)")
        }
    }

    /// The point cloud comes first: the starting cloud of a splat, shown as points, with the method that builds it.
    /// Nothing is trained here, and the Gaussian splat below is optional.
    private var pointCloudSection: some View {
        Section {
            Picker("Point cloud from", selection: pointCloudSourceBinding) {
                Text("Depth model").tag(PointCloudSource.depthModel)
                Text("LingBot-Map").tag(PointCloudSource.lingBot)
                    .disabled(document.wrappedValue.contents.manifest.poseMethod != .lingBot)
            }
            .disabled(model.isBuildingCloud)
            .help("Which method builds the point cloud. LingBot-Map needs LingBot-Map poses.")
            DepthEstimatorRow(pipeline: pipeline, document: document, isTraining: model.isTraining || model.isBuildingCloud)
            if model.isBuildingCloud {
                TaskProgressRow(status: model.pointCloudStatus ?? "Generating\u{2026}") {
                    model.cancelPointCloud()
                }
                depthPreviewRow
            } else {
                // Once there is a point cloud or a trained splat, this is a redo and no longer the main action.
                let isDone: Bool = model.pointCloudSummary != nil
                    || !document.wrappedValue.contents.manifest.checkpoints.isEmpty
                Button(isDone ? "Regenerate Point Cloud" : "Generate Point Cloud") {
                    model.showDenseCloud(document: document)
                }
                .buttonStyle(isDone ? AnyPrimitiveButtonStyle(.glass) : AnyPrimitiveButtonStyle(.glassProminent))
                .disabled(model.isTraining || document.wrappedValue.contents.manifest.imageFiles.isEmpty)
                .help("Builds the point cloud with the chosen method and shows it as points. Nothing is trained.")
            }
            if let summary = model.pointCloudSummary {
                LabeledContent("Points", value: summary)
            }
        } header: {
            Text("3 · Point Cloud")
        }
    }

    // MARK: - Progress

    /// The progress bar and the iteration and PSNR rows in both modes. Expert mode adds the remaining measurements.
    @ViewBuilder
    private func progressRows(_ progress: TrainingProgress) -> some View {
        ProgressView(value: Double(progress.iteration),
                     total: Double(max(progress.totalIterations, 1)))
            .accessibilityLabel("Training progress")
        LabeledContent("Iteration", value: "\(progress.iteration) of \(progress.totalIterations)")
        LabeledContent("PSNR", value: progress.psnr.map { String(format: "%.2f dB", $0) } ?? "\u{2014}")
        if mode == .expert {
            LabeledContent("Loss", value: progress.loss.map { String(format: "%.4f", $0) } ?? "\u{2014}")
            LabeledContent("Gaussians", value: progress.gaussianCount.formatted())
            LabeledContent("Iterations/s", value: String(format: "%.1f", progress.iterationsPerSecond))
            LabeledContent("Phase", value: Self.phaseLabel(progress.phase))
            if let heldOut = progress.heldOut {
                LabeledContent("Held-out PSNR", value: String(format: "%.2f dB", heldOut.psnr))
                LabeledContent("Held-out SSIM", value: String(format: "%.3f", heldOut.ssim))
            }
            if let best = progress.bestIteration {
                LabeledContent("Best iteration", value: best.formatted())
            }
            if let depthLoss = progress.depthLoss {
                LabeledContent("Depth loss", value: String(format: "%.4f", depthLoss))
            }
        }
    }

    // MARK: - Preset

    /// Fast, Standard or Quality. Shows "Custom" when the stored settings match none of them.
    private var presetPicker: some View {
        let configuration: TrainingConfiguration = document.wrappedValue.contents.manifest.training
        let current: TrainingPreset? = Self.preset(for: configuration)
        return Group {
            Picker("Preset", selection: presetBinding) {
                ForEach(TrainingPreset.allCases, id: \.self) { preset in
                    Text(Self.presetName(preset)).tag(Optional(preset))
                }
                if current == nil {
                    Text("Custom").tag(TrainingPreset?.none)
                }
            }
            .disabled(model.isTraining)
            .help("Fast, Standard and Quality set the image size and the number of iterations.")
            if let preset = current {
                Text("\(preset.maxImageSide) px images, \(preset.iterations.formatted()) iterations.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            } else {
                Text("Custom settings from this project.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            if model.isTraining {
                Text("Stop the run to change the preset.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
    }

    /// The longer image side the photos are read at, in pixels. It overrides the preset's value. The photos are
    /// reduced by a whole factor, so the effective size steps: 1200 px photos train at 1200, 600 or 400 px.
    private var resolutionControl: some View {
        let current: Int = document.wrappedValue.contents.manifest.training.maxImageSide
        return VStack(alignment: .leading, spacing: 4) {
            Slider(value: Binding(
                get: { Double(current) },
                set: { value in
                    document.wrappedValue.contents.manifest.training.maxImageSide = Int(value.rounded())
                }
            ), in: 400...2400, step: 100) {
                Text("Working resolution")
            }
            .disabled(model.isTraining)
            .accessibilityValue("\(current) pixels")
            Text("Longer side up to \(current) px. Higher values train slower and use more memory.")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
    }

    /// Focus on the object: train only the cylinder the camera poses point at. On by default; the size scales the cylinder.
    private var focusControl: some View {
        let settings: ObjectRegionSettings = document.wrappedValue.contents.manifest.training.effectiveObjectRegion
        return VStack(alignment: .leading, spacing: 4) {
            Toggle("Focus on the object", isOn: focusBinding)
                .disabled(model.isTraining)
                .help("Train only the cylinder around the object the cameras look at. The background is not reconstructed.")
            if settings.isEnabled {
                Slider(value: Binding(
                    get: { Double(settings.radiusScale) },
                    set: { value in
                        var updated: ObjectRegionSettings = document.wrappedValue.contents.manifest.training.effectiveObjectRegion
                        updated.radiusScale = Float(value)
                        document.wrappedValue.contents.manifest.training.objectRegion = updated
                    }
                ), in: 0.5...2.0, step: 0.1) {
                    Text("Object size")
                }
                .disabled(model.isTraining)
                .accessibilityValue(String(format: "%.1f times the default", settings.radiusScale))
                Text("A taller cylinder than wide. Larger sizes keep more of the scene.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var focusBinding: Binding<Bool> {
        Binding(
            get: { document.wrappedValue.contents.manifest.training.effectiveObjectRegion.isEnabled },
            set: { enabled in
                var updated: ObjectRegionSettings = document.wrappedValue.contents.manifest.training.effectiveObjectRegion
                updated.isEnabled = enabled
                document.wrappedValue.contents.manifest.training.objectRegion = updated
            }
        )
    }

    private var presetBinding: Binding<TrainingPreset?> {
        Binding(
            get: { Self.preset(for: document.wrappedValue.contents.manifest.training) },
            set: { newValue in
                guard let preset = newValue else { return }
                preset.apply(to: &document.wrappedValue.contents.manifest.training)
            }
        )
    }

    // MARK: - Primary action

    /// One primary action (Train). While a run is active, Pause or Resume and Stop use bordered buttons.
    /// With a stored checkpoint, Continue Training is the primary action and Retrain from Scratch is bordered.
    @ViewBuilder
    private var trainingControls: some View {
        if model.isTraining {
            HStack {
                Button(model.isPaused ? "Resume" : "Pause") {
                    model.togglePause()
                }
                .buttonStyle(.bordered)
                .help(model.isPaused ? "Continue the paused run." : "Pause the run. Resume continues it.")
                Button("Stop") {
                    model.stop()
                }
                .buttonStyle(.bordered)
                .help("End the run. The model reached so far is kept.")
            }
        } else if model.canContinue(document.wrappedValue.contents) {
            Button("Continue Training") {
                model.continueTraining(document: document)
            }
            .buttonStyle(.glassProminent)
            .help("Keep optimizing the saved model for more iterations.")
            Button("Retrain from Scratch") {
                model.startTraining(document: document)
            }
            .buttonStyle(.bordered)
            .help("Discard the saved model and train again with the current preset.")
            if mode == .expert {
                continueOptions
            }
        } else {
            Button("Train") {
                model.startTraining(document: document)
            }
            .buttonStyle(.glassProminent)
            .help("Reconstruct the scene from the imported photos with the current preset.")
        }
    }

    private var pointCloudSourceBinding: Binding<PointCloudSource> {
        Binding(
            get: { document.wrappedValue.contents.manifest.training.denseInit.source },
            set: { source in
                document.wrappedValue.contents.manifest.training.denseInit.source = source
            }
        )
    }

    /// Round length, endless mode and Gaussian growth for "Continue Training".
    private var continueOptions: some View {
        let settings = Bindable(model)
        return DisclosureGroup("Continue Options") {
            Picker("Iterations per round", selection: settings.continuation.roundIterations) {
                ForEach(Self.roundChoices, id: \.self) { iterations in
                    Text(iterations.formatted()).tag(iterations)
                }
            }
            Toggle("Train until stopped", isOn: settings.continuation.isEndless)
                .help("Run rounds until you press Stop.")
            Text("Rounds repeat until you press Stop. The model is saved after every round.")
                .font(.footnote)
                .foregroundStyle(.secondary)
            Toggle("Add more Gaussians", isOn: settings.continuation.addGaussians)
                .help("Let the model grow beyond its current number of Gaussians, up to the limit below.")
            Picker("Gaussian limit", selection: settings.continuation.maxGaussians) {
                ForEach(Self.gaussianLimitChoices, id: \.self) { limit in
                    Text(limit.formatted()).tag(limit)
                }
            }
            .disabled(!model.continuation.addGaussians)
            Text(model.continuation.addGaussians
                 ? "The device memory budget can still cap the limit."
                 : "Turn on Add more Gaussians to choose a limit.")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
        .disabled(model.isTraining)
    }

    // MARK: - Helpers

    /// Iterations per continuation round offered in the picker.
    private static let roundChoices: [Int] = [1_000, 2_000, 5_000, 10_000, 20_000]
    /// Gaussian ceilings offered when "Add more Gaussians" is on. The device memory budget can still cap them.
    private static let gaussianLimitChoices: [Int] = [1_000_000, 2_000_000, 3_000_000, 5_000_000]

    private static func preset(for configuration: TrainingConfiguration) -> TrainingPreset? {
        TrainingPreset.allCases.first { preset in
            preset.maxImageSide == configuration.maxImageSide && preset.iterations == configuration.iterations
        }
    }

    /// What the run is doing now: the plain run, the held-out iteration choice, or the final retrain.
    private static func phaseLabel(_ phase: TrainingPhase) -> String {
        switch phase {
        case .single:
            return "Training"
        case .selection(let heldOutView):
            return "Choosing iteration (holding out \(heldOutView))"
        case .final(let stopIteration):
            return "Final training to \(stopIteration.formatted())"
        }
    }

    /// The picker label: "Fast", "Standard" or "Quality". The image size and iterations are shown below the picker.
    private static func presetName(_ preset: TrainingPreset) -> String {
        preset.rawValue.capitalized
    }
}
