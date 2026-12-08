import SwiftUI

/// The Export tab: Save Image, Export Flight Video and the PLY, SPLAT and SPZ exports. The app version and the update
/// check live in Settings › General. Available in both modes.
struct ExportTab: View {
    let model: ProjectModel

    var body: some View {
        Form {
            if let viewer = model.viewer {
                Section {
                    // Opens the same sheet as the toolbar's Export button.
                    Button("Export Scene\u{2026}") {
                        viewer.exportRequest = .cloud(.ply)
                    }
                    .buttonStyle(.glassProminent)
                    .help("Saves the scene as .ply, .splat or .spz for other 3D apps")
                    Button("Export Web Page\u{2026}") {
                        viewer.exportRequest = .webPage
                    }
                    .buttonStyle(.glass)
                    .help("Saves a web page that shows the scene in any browser")
                } header: {
                    Text("Scene")
                } footer: {
                    Text("Deleted Gaussians stay out of every export.")
                }
            }
            Section("Image and Video") {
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
