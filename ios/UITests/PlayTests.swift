import XCTest

/// Starts the built-in demo and checks that frames keep arriving while it is being played.
final class PlayTests: XCTestCase {
    private func keep(_ name: String) {
        let shot = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        shot.name = name
        shot.lifetime = .keepAlways
        add(shot)
    }
    private func frames(_ screen: XCUIElement) -> Int { Int(screen.value as? String ?? "") ?? 0 }

    func testDemoPlays() {
        let app = XCUIApplication()
        app.launch()
        XCTAssertTrue(app.buttons["demo"].waitForExistence(timeout: 30))
        keep("1-library")
        app.buttons["demo"].tap()
        let screen = app.descendants(matching: .any)["screen"]
        XCTAssertTrue(screen.waitForExistence(timeout: 30))
        sleep(4)
        let first = frames(screen)
        keep("2-portrait")
        XCUIDevice.shared.orientation = .landscapeLeft
        sleep(3)
        screen.coordinate(withNormalizedOffset: CGVector(dx: 0.65, dy: 0.35)).press(forDuration: 1.5)
        keep("3-landscape")
        let second = frames(screen)
        XCTAssertGreaterThan(first, 10, "no frames were drawn")
        XCTAssertGreaterThan(second, first + 20, "the picture stopped updating")
        print("FRAMES first=\(first) second=\(second)")
        app.buttons["Pause"].tap()
        XCTAssertTrue(app.buttons["Quit game"].waitForExistence(timeout: 10))
        app.buttons["Quit game"].tap()
        XCTAssertTrue(app.buttons["demo"].waitForExistence(timeout: 10))
    }
}
