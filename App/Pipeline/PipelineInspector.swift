import AppKit
import SwiftUI
import SplatCore
import SplatDepth
import SplatIO
import SplatLingBot
import UniformTypeIdentifiers

/// The kinds of capture the user can add. Each one opens its importer and runs its import.
enum CaptureKind: Hashable {
    case photos
    case video
    case colmap
    case arkit
}

/// Presents the capture importers for `choice` and runs the matching import. The inspector's input section and the
/// guided start card both attach it, so both entry points run the same imports.
struct CaptureImporters: ViewModifier {
    @Binding var choice: CaptureKind?
    let document: Binding<ProjectDocument>
    let project: ProjectModel
    let pipeline: PipelineModel

    func body(content: Content) -> some View {
        content
            .fileImporter(isPresented: isPresented(.photos), allowedContentTypes: [.folder]) { result in
                handlePhotos(result)
            }
            .fileImporter(isPresented: isPresented(.video), allowedContentTypes: [.movie]) { result in
                handleVideo(result)
            }
            .fileImporter(isPresented: isPresented(.colmap), allowedContentTypes: [.folder]) { result in
                handlePoseFolder(result, arkit: false)
            }
            .fileImporter(isPresented: isPresented(.arkit), allowedContentTypes: [.folder]) { result in
                handlePoseFolder(result, arkit: true)
            }
    }

    /// `true` while `kind` is the chosen capture. Dismissing the panel clears the choice.
    private func isPresented(_ kind: CaptureKind) -> Binding<Bool> {
        Binding(
            get: { choice == kind },
            set: { presented in
                if !presented, choice == kind {
                    choice = nil
                }
            }
        )
    }

    private func handlePhotos(_ result: Result<URL, Error>) {
        switch result {
        case .success(let url):
            pipeline.importPhotos(folder: url)
        case .failure(let error):
            pipeline.errorMessage = error.localizedDescription
        }
    }

    private func handleVideo(_ result: Result<URL, Error>) {
        switch result {
        case .success(let url):
            pipeline.importVideo(url: url)
        case .failure(let error):
            pipeline.errorMessage = error.localizedDescription
        }
    }

    private func handlePoseFolder(_ result: Result<URL, Error>, arkit: Bool) {
        switch result {
        case .success(let url):
            if arkit {
                project.importARKit(folder: url, into: document)
            } else {
                project.importCOLMAP(folder: url, into: document)
            }
        case .failure(let error):
            project.errorMessage = error.localizedDescription
        }
    }
}

extension View {
    /// Attaches the capture importers. See `CaptureImporters`.
    func captureImporters(choice: Binding<CaptureKind?>,
                          document: Binding<ProjectDocument>,
                          project: ProjectModel,
                          pipeline: PipelineModel) -> some View {
        modifier(CaptureImporters(choice: choice, document: document, project: project, pipeline: pipeline))
    }
}

extension PipelineModel {
    /// Why "Estimate Poses" is unavailable, or `nil` when it can run. Shown as a footnote under the button.
    var poseDisabledReason: String? {
        if isScanning {
            return "Wait until the frames are read."
        }
        if isEstimating {
            return nil
        }
        if scanFailed {
            return "The frames could not be read. Choose the capture again."
        }
        if plan == nil || (plan?.selectedCount ?? 0) == 0 {
            return "Select at least one frame first."
        }
        return nil
    }
}

/// Sections of the inspector for the input stage: the entry points while nothing is pending, then the frame
/// selection and the pose estimation. Shown while the project has no images.
struct PipelineInspector: View {
    let document: Binding<ProjectDocument>
    let project: ProjectModel
    let pipeline: PipelineModel
    @State private var choice: CaptureKind?

    var body: some View {
        Group {
            if pipeline.source == nil {
                entrySection
            } else {
                framesSection
                posesSection
            }
        }
        .captureImporters(choice: $choice, document: document, project: project, pipeline: pipeline)
    }

    // MARK: - Sections

    private var entrySection: some View {
        Section("1 · Add a Capture") {
            Button("Photos\u{2026}") {
                choice = .photos
            }
            .help("A folder of photos. Frames are picked from them.")
            Button("Video\u{2026}") {
                choice = .video
            }
            .help("A movie file. It is sampled into frames.")
            Button("Import COLMAP\u{2026}") {
                choice = .colmap
            }
            .help("A COLMAP folder with sparse/0 and an images folder. Its poses are used as they are.")
            Button("Import ARKit Capture\u{2026}") {
                choice = .arkit
            }
            .help("A folder with capture.json and the images it names.")
            Text("Photos and video need poses. COLMAP and ARKit captures bring their own.")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
    }

    private var framesSection: some View {
        Section("1 · Frames") {
            if pipeline.isScanning {
                HStack(spacing: 8) {
                    ProgressView()
                        .controlSize(.small)
                    Text(scanningText)
                }
            }
            if pipeline.photoDepthCount > 0 {
                Text("Depth maps found for \(pipeline.photoDepthCount) photo\(pipeline.photoDepthCount == 1 ? "" : "s"). They are used automatically.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            if pipeline.plan != nil {
                if case .video = pipeline.source {
                    Picker("Sampling interval", selection: intervalBinding) {
                        ForEach(PipelineModel.sampleIntervals, id: \.self) { interval in
                            Text("\(interval.formatted()) s").tag(interval)
                        }
                    }
                    .disabled(pipeline.isScanning || pipeline.isEstimating)
                }
                Toggle("Use all frames", isOn: usesAllBinding)
                    .disabled(pipeline.isEstimating)
                if !pipeline.usesAllFrames {
                    Stepper(value: bestCountBinding, in: 1...max(1, pipeline.candidates.count)) {
                        LabeledContent("Best frames", value: pipeline.bestCount.formatted())
                    }
                    .disabled(pipeline.isEstimating)
                }
                LabeledContent("Selected", value: selectionText)
                if let warning = pipeline.plan?.warning {
                    Text(PipelineModel.warningText(warning))
                        .foregroundStyle(.secondary)
                }
                Text("Changing the mode or the interval resets manual changes.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                Button("Discard Frames") {
                    pipeline.discard()
                }
                .buttonStyle(.bordered)
            }
            if pipeline.scanFailed {
                Text("Choose the capture again or pick a different one.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var posesSection: some View {
        Section("2 · Poses") {
            Picker("Method", selection: methodBinding) {
                ForEach(PoseMethodPreference.allCases, id: \.self) { preference in
                    Text(preference.title)
                        .disabled((preference == .depthAnything3 && pipeline.da3PackageURL == nil)
                                  || (preference == .lingBot && !pipeline.canUseLingBot))
                        .tag(preference)
                }
            }
            .disabled(pipeline.isEstimating)
            .help("How the camera poses are found. Automatic falls back to Depth Anything 3 when its package is installed. LingBot-Map runs on videos with imported weights.")
            if pipeline.poseMethodPreference == .lingBot, let reason = pipeline.lingBotUnavailableReason {
                Text(reason)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                if pipeline.lingBotWeightsURL == nil {
                    SettingsLink {
                        Text("Manage Models\u{2026}")
                    }
                    .buttonStyle(.bordered)
                }
            }
            if pipeline.isEstimating {
                TaskProgressRow(status: pipeline.estimationStatus ?? "Estimating poses\u{2026}") {
                    pipeline.cancelEstimation()
                }
            } else {
                Button("Estimate Poses") {
                    pipeline.estimatePoses(document: document, project: project)
                }
                .buttonStyle(.glassProminent)
                .disabled(!pipeline.canEstimatePoses)
                .help("Finds the camera pose of every selected frame.")
                if let reason = pipeline.poseDisabledReason {
                    Text(reason)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            Text(Self.methodSummary(pipeline.poseMethodPreference))
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
    }

    /// One line on what the chosen pose method does and when it fits.
    static func methodSummary(_ preference: PoseMethodPreference) -> String {
        switch preference {
        case .automatic:
            return "Apple Photogrammetry first, then Depth Anything 3 if that fails."
        case .apple:
            return "Registers the frames on this Mac. The most accurate choice for photos."
        case .depthAnything3:
            return "Pose-free estimate. Works on hard captures; novel views are less sharp."
        case .lingBot:
            return "Streams the video in overlapping windows. Made for long videos."
        }
    }

    // MARK: - Bindings and text

    private var methodBinding: Binding<PoseMethodPreference> {
        Binding(get: { pipeline.poseMethodPreference },
                set: { pipeline.setPoseMethodPreference($0) })
    }

    private var usesAllBinding: Binding<Bool> {
        Binding(get: { pipeline.usesAllFrames },
                set: { pipeline.setUsesAllFrames($0) })
    }

    private var bestCountBinding: Binding<Int> {
        Binding(get: { pipeline.bestCount },
                set: { pipeline.setBestCount($0) })
    }

    private var intervalBinding: Binding<Double> {
        Binding(get: { pipeline.sampleInterval },
                set: { pipeline.setSampleInterval($0) })
    }

    private var scanningText: String {
        if case .video = pipeline.source {
            return "Scoring the video frames\u{2026}"
        }
        return "Reading the photos\u{2026}"
    }

    private var selectionText: String {
        let total: Int = pipeline.candidates.count
        let selected: Int = pipeline.plan?.selectedCount ?? 0
        return "\(selected.formatted()) of \(total.formatted())"
    }

}

/// The four workflow steps with a status each, matching the numbered sections below. Steps that a COLMAP or ARKit import does without are skipped.
struct PipelineStepList: View {
    let manifest: ProjectManifest
    let pipeline: PipelineModel
    let project: ProjectModel

    var body: some View {
        Section("Progress") {
            ForEach(entries) { entry in
                StepRow(entry: entry)
            }
        }
    }

    private var entries: [StepEntry] {
        let fromFrames: Bool = manifest.source != nil
            && manifest.inputKind != .video
            && manifest.inputKind != .photos
        let posesPresent: Bool = manifest.source != nil && !manifest.imageFiles.isEmpty

        let framesState: StepState
        if fromFrames {
            framesState = .skipped
        } else if pipeline.isScanning {
            framesState = .running
        } else if pipeline.scanFailed {
            framesState = .failed
        } else if pipeline.hasCandidates || posesPresent {
            framesState = .done
        } else {
            framesState = .pending
        }

        let posesState: StepState
        if fromFrames {
            posesState = .skipped
        } else if pipeline.isEstimating {
            posesState = .running
        } else if pipeline.estimationFailed {
            posesState = .failed
        } else if posesPresent {
            posesState = .done
        } else {
            posesState = .pending
        }

        // Step 3 is the point cloud. Model readiness is in Settings › Models, not a workflow step.
        let pointCloudState: StepState
        if project.isBuildingCloud {
            pointCloudState = .running
        } else if project.pointCloudSummary != nil || !manifest.checkpoints.isEmpty {
            pointCloudState = .done
        } else {
            pointCloudState = .pending
        }

        let trainState: StepState
        if project.isTraining {
            trainState = .running
        } else if case .failed? = project.progress?.state {
            trainState = .failed
        } else if !manifest.checkpoints.isEmpty {
            trainState = .done
        } else {
            trainState = .pending
        }

        return [
            StepEntry(id: 0, title: "1 · Capture", state: framesState),
            StepEntry(id: 1, title: "2 · Poses", state: posesState),
            StepEntry(id: 2, title: "3 · Point Cloud", state: pointCloudState),
            StepEntry(id: 3, title: "4 · Gaussian Splat", state: trainState)
        ]
    }
}

/// Status of one pipeline step.
enum StepState: Equatable {
    case pending
    case running
    case done
    case failed
    case skipped

    var label: String {
        switch self {
        case .pending: "Waiting"
        case .running: "Running"
        case .done: "Done"
        case .failed: "Failed"
        case .skipped: "Skipped"
        }
    }
}

private struct StepEntry: Identifiable {
    let id: Int
    let title: String
    let state: StepState
}

private struct StepRow: View {
    let entry: StepEntry

    var body: some View {
        HStack(spacing: 8) {
            indicator
                .frame(width: 18)
            Text(entry.title)
            Spacer()
            Text(entry.state.label)
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder
    private var indicator: some View {
        switch entry.state {
        case .pending:
            Image(systemName: "circle")
                .foregroundStyle(.secondary)
                .accessibilityHidden(true)
        case .running:
            ProgressView()
                .controlSize(.small)
                .accessibilityHidden(true)
        case .done:
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(.green)
                .accessibilityHidden(true)
        case .failed:
            Image(systemName: "exclamationmark.circle.fill")
                .foregroundStyle(.red)
                .accessibilityHidden(true)
        case .skipped:
            Image(systemName: "minus.circle")
                .foregroundStyle(.secondary)
                .accessibilityHidden(true)
        }
    }
}

/// Depth Model section: the depth estimator picker and one row per downloadable depth model, with its state,
/// download with progress and cancel, and removal. Training uses the picked estimator when the depth prior is on.
extension DepthEstimatorKind {
    /// Short name for the estimator picker, so it fits the inspector width. The full model name and size are in the rows.
    var pickerTitle: String {
        switch self {
        case .automatic: "Automatic"
        case .depthAnythingV2Small: "Depth Anything V2"
        case .moge2Small: "MoGe-2"
        case .depthAnything3: "Depth Anything 3 (pose-free package)"
        case .lingBot: "LingBot-Map (video depth)"
        }
    }
}

/// The depth models on this Mac: one row per downloadable model, with Download, Cancel and Remove. Lives in
/// Settings › Models; the choice of estimator for a project sits in its point cloud step (DepthEstimatorRow).
struct DepthModelSection: View {
    let pipeline: PipelineModel
    let isTraining: Bool

    var body: some View {
        Section {
            Text("Gives depth guidance to projects without depth maps. Depth Anything 3 \u{00A9} ByteDance, Apache-2.0; converted to Core ML and quantised by SparseSplat.")
                .font(.footnote)
                .foregroundStyle(.secondary)
            ForEach(PipelineModel.depthDescriptors, id: \.id) { descriptor in
                DepthModelRow(pipeline: pipeline, descriptor: descriptor, isTraining: isTraining)
            }
        } header: {
            Text("Depth Models")
        }
        .task {
            await pipeline.refreshDepthStatus()
            await pipeline.refreshDA3Package()
        }
    }
}

/// The depth estimator a project uses, in its point cloud step. Says what is missing and links to Settings.
struct DepthEstimatorRow: View {
    let pipeline: PipelineModel
    let document: Binding<ProjectDocument>
    let isTraining: Bool

    var body: some View {
        let manifest: ProjectManifest = document.wrappedValue.contents.manifest
        let selected: DepthEstimatorKind = manifest.training.depthPrior.estimator
        // With the point cloud from LingBot-Map, LingBot's own depth is used; the choice here has no effect then.
        let usesLingBot: Bool = manifest.training.denseInit.source == .lingBot && manifest.poseMethod == .lingBot
        Group {
            if usesLingBot {
                LabeledContent("Depth model", value: "LingBot-Map")
            } else {
            Picker("Depth model", selection: estimatorBinding) {
                ForEach(DepthEstimatorKind.allCases, id: \.self) { kind in
                    Text(kind.pickerTitle).tag(kind)
                }
            }
            .disabled(isTraining)
            .help("The model that estimates depth for each image. Manage the models in Settings › Models.")
            }
            if selected == .automatic && !usesLingBot {
                Text("Uses Depth Anything 3 when its package is available (bundled or imported), otherwise Depth Anything V2 Small.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            if usesLingBot {
                Text("The point cloud comes from LingBot-Map's own depth.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            } else if isTraining {
                Text("Stop the run to change the depth estimator.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            } else if !pipeline.isDepthReady(selected) {
                Text(selected == .lingBot
                     ? "Needs the LingBot-Map weights. Get them in Settings › Models."
                     : selected.needsImportedPackage
                     ? "Needs the Depth Anything 3 package. Import it in Settings › Models."
                     : "Download this model in Settings › Models.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            } else if selected == .lingBot {
                Text("LingBot-Map gives one consistent depth for all training views from a single streaming pass, which suits dense clouds from video.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            } else if selected.needsImportedPackage {
                Text("Experimental: uses the pose-free Depth Anything 3 package for multi-view depth.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            if !usesLingBot && !pipeline.isDepthReady(selected) {
                SettingsLink {
                    Text("Manage Models\u{2026}")
                }
                .buttonStyle(.bordered)
            }
        }
        .task {
            await pipeline.refreshDepthStatus()
            await pipeline.refreshDA3Package()
        }
    }

    /// The estimator stored in the project's training settings.
    private var estimatorBinding: Binding<DepthEstimatorKind> {
        Binding(
            get: { document.wrappedValue.contents.manifest.training.depthPrior.estimator },
            set: { kind in
                document.wrappedValue.contents.manifest.training.depthPrior.estimator = kind
            }
        )
    }
}

/// One depth model: name, size and licence, its state, and the Download, Cancel and Remove controls.
private struct DepthModelRow: View {
    let pipeline: PipelineModel
    let descriptor: ModelDescriptor
    let isTraining: Bool
    @State private var isConfirmingRemoval = false

    var body: some View {
        let size: String = ByteCountFormatter.string(fromByteCount: descriptor.totalSizeBytes, countStyle: .file)
        let state: DepthModelState = pipeline.depthState(descriptor)
        VStack(alignment: .leading, spacing: 6) {
            LabeledContent(descriptor.displayName, value: statusText(state))
            Text("\(size) \u{00B7} \(descriptor.license)")
                .font(.footnote)
                .foregroundStyle(.secondary)
            if let progress = state.progress {
                ProgressView(value: progress, total: 1)
                Button("Cancel Download") {
                    pipeline.cancelDepthDownload(descriptor)
                }
                .buttonStyle(.bordered)
            } else {
                if pipeline.depthCanDownload(descriptor) {
                    Button(downloadTitle(state: state, size: size)) {
                        pipeline.downloadDepthModel(descriptor)
                    }
                    .buttonStyle(.bordered)
                    .disabled(isTraining || pipeline.isDepthDownloading)
                }
                if case .ready? = state.status {
                    Button("Remove", role: .destructive) {
                        isConfirmingRemoval = true
                    }
                    .disabled(isTraining || pipeline.isDepthDownloading)
                }
            }
            if let error = state.error {
                Text(error)
                    .foregroundStyle(.red)
            }
        }
        .confirmationDialog("Remove \(descriptor.displayName)?", isPresented: $isConfirmingRemoval) {
            Button("Remove", role: .destructive) {
                pipeline.removeDepthModel(descriptor)
            }
        } message: {
            Text("The downloaded model is deleted. Download it again to use it for depth.")
        }
    }

    private func statusText(_ state: DepthModelState) -> String {
        if let progress = state.progress {
            return "Downloading \(Int((progress * 100).rounded()))%"
        }
        if state.error != nil, !isInstalled(state) {
            return "Failed"
        }
        switch state.status {
        case nil:
            return "Checking\u{2026}"
        case .notConfigured?:
            return "Not available in this build"
        case .missing?:
            return "Not installed"
        case .corrupt?:
            return "Damaged"
        case .ready?:
            return "Installed"
        }
    }

    private func isInstalled(_ state: DepthModelState) -> Bool {
        if case .ready? = state.status {
            return true
        }
        return false
    }

    private func downloadTitle(state: DepthModelState, size: String) -> String {
        if case .corrupt? = state.status {
            return "Download Again (\(size))"
        }
        return "Download (\(size))"
    }
}

/// LingBot-Map weights: whether the converted file is imported, how to produce it, import from disk and removal.
/// The weights are not bundled and not downloaded by the app: their licence is not cleared yet.
struct LingBotModelSection: View {
    let pipeline: PipelineModel
    @State private var isConfirmingRemoval = false

    /// Memory the model is meant for. Below it the section shows a warning; the run can still start.
    private static let recommendedMemoryBytes: UInt64 = 16 * 1024 * 1024 * 1024

    private static var hasRecommendedMemory: Bool {
        ProcessInfo.processInfo.physicalMemory >= recommendedMemoryBytes
    }

    /// The converted MLX checkpoint, a single safetensors file.
    private static let weightsType: UTType = UTType(filenameExtension: "safetensors") ?? .data

    var body: some View {
        Section {
            LabeledContent("LingBot-Map weights", value: statusText)
            Text("Poses and depth from video. Download and Convert fetches the 4.6 GB checkpoint from Hugging Face and prepares it on this Mac.")
                .font(.footnote)
                .foregroundStyle(.secondary)
            DisclosureGroup("Details") {
                VStack(alignment: .leading, spacing: 6) {
                    Text("The download (lingbot-map-long.pt) is checked by size and SHA-256, converted to lingbot-map-long-mlx-fp32.safetensors and then deleted.")
                    Text("Licence: Apache-2.0 for the code and the checkpoint, per the repository and the model card. Hugging Face flags the file as suspicious (1 of 74 scanners); its pickle holds only the standard PyTorch callables the converter reads.")
                    Text("To convert it yourself, use Tools/lingbot/convert_weights.py and import the .safetensors file.")
                }
                .font(.footnote)
                .foregroundStyle(.secondary)
            }
            if !Self.hasRecommendedMemory {
                Text("This Mac has less than 16 GB of memory. LingBot-Map may run out of memory. You can still start it.")
                    .font(.footnote)
                    .foregroundStyle(.orange)
            }
            if pipeline.lingBotWeightsURL == nil {
                if pipeline.isImportingLingBot {
                    Button("Cancel Download", role: .cancel) {
                        pipeline.cancelLingBotInstall()
                    }
                    .buttonStyle(.bordered)
                } else {
                    Button("Download and Convert") {
                        pipeline.installLingBot()
                    }
                    .buttonStyle(.bordered)
                    .disabled(pipeline.isEstimating)
                    .help("Downloads lingbot-map-long.pt (4.63 GB) from Hugging Face, checks it and converts it into the store. Runs only when pressed.")
                }
            }
            Button("Import Converted File\u{2026}") {
                chooseAndImport()
            }
            .buttonStyle(.bordered)
            .disabled(pipeline.isImportingLingBot || pipeline.isEstimating)
            .help("Import the converted LingBot-Map weights (.safetensors) from disk.")
            if pipeline.lingBotWeightsURL != nil {
                Button("Remove", role: .destructive) {
                    isConfirmingRemoval = true
                }
                .buttonStyle(.bordered)
                .disabled(pipeline.isImportingLingBot || pipeline.isEstimating)
            }
            if let error = pipeline.lingBotError {
                Text(error)
                    .foregroundStyle(.red)
            }
        } header: {
            Text("LingBot-Map")
        }
        .confirmationDialog("Remove the LingBot-Map weights?", isPresented: $isConfirmingRemoval) {
            Button("Remove", role: .destructive) {
                pipeline.removeLingBot()
            }
        } message: {
            Text("The imported file is deleted. Import it again to use LingBot-Map poses.")
        }
    }

    private var statusText: String {
        if let phase = pipeline.lingBotInstallPhase {
            switch phase {
            case let .downloading(fraction):
                return "Downloading \(Int(fraction * 100)) %"
            case .verifying:
                return "Checking\u{2026}"
            case let .converting(fraction):
                return "Converting \(Int(fraction * 100)) %"
            }
        }
        if pipeline.isImportingLingBot {
            return "Importing\u{2026}"
        }
        return pipeline.lingBotWeightsURL == nil ? "Not imported" : "Imported"
    }

    /// Opens a panel for the converted file. `runModal` keeps the panel on the main actor.
    private func chooseAndImport() {
        let panel = NSOpenPanel()
        panel.message = "Choose the converted LingBot-Map weights (.safetensors)."
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [Self.weightsType]
        guard panel.runModal() == .OK, let url = panel.url else {
            return
        }
        Task {
            await pipeline.importLingBot(from: url)
        }
    }
}

/// Pose-free model row: whether the converted Depth Anything 3 package is installed, import from a folder chosen
/// by the user, and removal. The model is not published, so it can only be imported.
struct PoseFreeModelSection: View {
    let pipeline: PipelineModel
    @State private var isConfirmingRemoval = false

    /// `.mlpackage` directory packages. Falls back to the generic package type when the extension is not registered.
    private static let packageType: UTType = UTType(filenameExtension: "mlpackage") ?? .package

    var body: some View {
        let descriptor: ModelDescriptor = PipelineModel.da3Descriptor
        // A bundled package is part of the app: nothing to import or remove.
        let isBundled: Bool = pipeline.da3Package?.isBundled ?? false
        Section {
            LabeledContent(descriptor.displayName, value: statusText)
            Text(isBundled
                 ? "Bundled with this app. Fallback when Apple Photogrammetry cannot register the photos. It estimates poses without a calibrated camera and is less accurate than Apple Photogrammetry."
                 : "Fallback when Apple Photogrammetry cannot register the photos. It estimates poses without a calibrated camera and is less accurate than Apple Photogrammetry. It is not published yet: convert it with Tools/da3/convert_da3.py and import the package.")
                .font(.footnote)
                .foregroundStyle(.secondary)
            if !isBundled {
                Button("Import Package\u{2026}") {
                    chooseAndImport()
                }
                .buttonStyle(.bordered)
                .disabled(pipeline.isImportingDA3 || pipeline.isEstimating)
                .help("Import a converted Depth Anything 3 package (.mlpackage) from disk.")
            }
            if pipeline.isEstimating {
                Text("Wait until the pose estimation finishes.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            // Only an imported copy can be removed. Removing it falls back to the bundled package, if any.
            if pipeline.da3Package != nil, !isBundled {
                Button("Remove", role: .destructive) {
                    isConfirmingRemoval = true
                }
                .buttonStyle(.bordered)
                .disabled(pipeline.isImportingDA3 || pipeline.isEstimating)
            }
            if let error = pipeline.da3Error {
                Text(error)
                    .foregroundStyle(.red)
            }
        } header: {
            Text("Pose-Free Model")
        }
        .task {
            await pipeline.refreshDA3Package()
        }
        .confirmationDialog("Remove the Pose-Free Model?", isPresented: $isConfirmingRemoval) {
            Button("Remove", role: .destructive) {
                pipeline.removeDA3Model()
            }
        } message: {
            Text("The imported package is deleted. Import it again to use Depth Anything 3 poses.")
        }
    }

    private var statusText: String {
        if pipeline.isImportingDA3 {
            return "Importing\u{2026}"
        }
        guard let package = pipeline.da3Package else {
            return "Not installed"
        }
        return package.isBundled ? "Bundled with the app" : "Installed"
    }

    /// Opens a panel that accepts both package directories and files, so the `.mlpackage` can be selected.
    /// `runModal` keeps the panel on the main actor.
    private func chooseAndImport() {
        let panel = NSOpenPanel()
        panel.message = "Choose the converted Depth Anything 3 package (.mlpackage)."
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [Self.packageType]
        guard panel.runModal() == .OK, let url = panel.url else {
            return
        }
        Task {
            await pipeline.importDA3Package(from: url)
        }
    }
}
