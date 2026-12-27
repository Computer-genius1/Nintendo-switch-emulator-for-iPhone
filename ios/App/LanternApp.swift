import SwiftUI

@main
struct LanternApp: App {
    @StateObject private var library = Library()

    var body: some Scene {
        WindowGroup {
            LibraryView()
                .environmentObject(library)
                .preferredColorScheme(.dark)
                .tint(Color(red: 1, green: 0.78, blue: 0.42))
        }
    }
}
