import XCTest

/// Starts the built-in demo and checks that frames keep arriving while it is being played.
final class PlayTests: XCTestCase {
    private func keep(_ name: String) {
        let shot = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        shot.name = name
        shot.lifetime = .keepAlways
        add(shot)
    }
    private func launch() -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments = ["-alwaysShowControls", "YES"]   // the simulator can report a controller
        XCUIDevice.shared.orientation = .portrait
        app.launch()
        return app
    }
    /// Asks tests/serve_open_requests.sh to open the file through iOS, and accepts the system's prompt if there is one.
    /// The simulator can take minutes over the first file, so this waits until `expected` shows up.
    private func openFromSystem(_ file: URL, until expected: XCUIElement) throws -> Bool {
        try file.path.write(toFile: "/tmp/lantern-open-request", atomically: true, encoding: .utf8)
        let prompt = XCUIApplication(bundleIdentifier: "com.apple.springboard").buttons["Open"]
        let microphone = XCUIApplication(bundleIdentifier: "com.apple.springboard").buttons["Allow"]
        let start = Date()
        while Date().timeIntervalSince(start) < 240 {
            if prompt.exists { prompt.tap() }
            if microphone.exists { microphone.tap(); print("FRAMES allowed the microphone") }
            if expected.waitForExistence(timeout: 2) {
                print("FRAMES file opened after \(Int(Date().timeIntervalSince(start))) s")
                return true
            }
        }
        keep("open-failed")
        return false
    }
    private func frames(_ screen: XCUIElement) -> Int { Int(screen.value as? String ?? "") ?? 0 }

    func testDemoPlays() {
        let app = launch()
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
        XCTAssertTrue(app.buttons["A"].exists)
        for name in ["A", "B", "X", "Y", "Up", "Down", "Left", "Right", "L", "ZL", "R", "ZR", "Minus", "Plus"] {
            print("LAYOUT \(name) \(app.buttons[name].frame) in \(app.frame)")
        }
        let second = frames(screen)
        XCTAssertGreaterThan(first, 10, "no frames were drawn")
        XCTAssertGreaterThan(second, first + 20, "the picture stopped updating")
        print("FRAMES first=\(first) second=\(second)")
        app.buttons["Pause"].tap()
        XCTAssertTrue(app.buttons["Quit game"].waitForExistence(timeout: 10))
        app.buttons["Quit game"].tap()
        XCTAssertTrue(app.buttons["demo"].waitForExistence(timeout: 10))
    }

    /// Opening a file adds it to the library and starts it at once.
    func testOpeningAFilePlaysIt() throws {
        let demo = try XCTUnwrap(Bundle(for: PlayTests.self).url(forResource: "demo", withExtension: "nro"))
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("My Game.nro")
        try? FileManager.default.removeItem(at: file)
        try FileManager.default.copyItem(at: demo, to: file)
        let app = launch()
        XCTAssertTrue(app.buttons["demo"].waitForExistence(timeout: 30))
        let screen = app.descendants(matching: .any)["screen"]
        if try !openFromSystem(file, until: screen) {
            print("SCREEN \(app.debugDescription.replacingOccurrences(of: "\n", with: "\nSCREEN "))")
            return XCTFail("the game did not start")
        }
        sleep(3)
        XCTAssertGreaterThan(frames(screen), 10)
        app.buttons["Pause"].tap()
        XCTAssertTrue(app.buttons["Quit game"].waitForExistence(timeout: 10))
        app.buttons["Quit game"].tap()
        XCTAssertTrue(app.buttons["My Game.nro"].waitForExistence(timeout: 10))

        // A packaged commercial game gets an explanation. Only the file signature matters here.
        let packaged = FileManager.default.temporaryDirectory.appendingPathComponent("packaged.nro")
        try (Data("PFS0".utf8) + Data(count: 1000)).write(to: packaged)
        XCTAssertTrue(try openFromSystem(packaged, until: app.alerts["This game is encrypted"]))
        keep("4-unsupported")
    }

    /// A program asks for text, turns the answer down once, then accepts it and ends.
    func testTypingText() throws {
        let program = try XCTUnwrap(Bundle(for: PlayTests.self).url(forResource: "selftest", withExtension: "nro"))
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("Keyboard.nro")
        try? FileManager.default.removeItem(at: file)
        try FileManager.default.copyItem(at: program, to: file)
        let app = launch()
        XCTAssertTrue(app.buttons["demo"].waitForExistence(timeout: 30))
        let prompt = app.alerts["Title"]
        guard try openFromSystem(file, until: prompt) else {
            print("SCREEN \(app.debugDescription.replacingOccurrences(of: "\n", with: "\nSCREEN "))")
            return XCTFail("the program did not ask for text")
        }
        let field = prompt.textFields.firstMatch
        XCTAssertEqual(field.value as? String, "before")
        field.typeText(" and after")
        keep("5-text")
        prompt.buttons["OK"].tap()
        XCTAssertTrue(prompt.staticTexts["try again"].waitForExistence(timeout: 20))
        XCTAssertEqual(prompt.textFields.firstMatch.value as? String, "before and after")
        keep("6-text-again")
        prompt.buttons["OK"].tap()
        XCTAssertTrue(app.buttons["Keyboard.nro"].waitForExistence(timeout: 30), "the program did not end")
    }
}
