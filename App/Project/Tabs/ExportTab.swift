import SwiftUI

/// The Export tab: Save Image, Export Flight Video and the PLY, SPLAT and SPZ exports. The app version and the update
/// check live in Settings › General. Available in both modes.
struct ExportTab: View {
    let model: ProjectModel

    var body: some View {
        Form {
            Section("Export") {
                if let viewer = model.viewer {
                    ViewportExportControls(viewer: viewer)
                } else {
                    Text("Generate a point cloud or train a Gaussian splat, then export it as an image, a video or a .ply, .splat or .spz file.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            // INTEGRATION POINT: export tab (web export goes here)
        }
        .formStyle(.grouped)
    }
}
