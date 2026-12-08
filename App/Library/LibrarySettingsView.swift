import AppKit
import SwiftUI

/// Settings › General: the library folder, with Change and Reveal in Finder. A section; SettingsView supplies the form.
struct LibrarySettingsView: View {
    let folder: LibraryFolder

    var body: some View {
        Section("Library") {
            LabeledContent("Library Folder") {
                // One line, home as ~ and the middle shortened; the full path is in the tooltip.
                Text(folder.displayPath.map { ($0 as NSString).abbreviatingWithTildeInPath } ?? "Not chosen")
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(folder.displayPath ?? "")
            }
            HStack {
                Button("Change\u{2026}") {
                    folder.chooseWithPanel()
                }
                Button("Reveal in Finder") {
                    if let url = folder.readyURL {
                        NSWorkspace.shared.activateFileViewerSelecting([url])
                    }
                }
                .disabled(folder.readyURL == nil)
            }
            Text("Every project in this folder appears in the library. A project is a .gsproj package.")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
    }
}
