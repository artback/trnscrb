# trnscrb — Homebrew formula
#
# Install:  brew tap artback/trnscrb && brew install trnscrb
#
# Build requirements:
#   - Swift toolchain (Xcode Command Line Tools sufficient)
#   - CTranslate2 runtime (installed via pip during build)
#   - ONNX Runtime (installed via pip during build)
#
# The formula builds the Swift app from source, creates the .app bundle,
# and installs it to the Homebrew prefix with the CT2 + ONNX runtimes.

class Trnscrb < Formula
  desc "Local meeting transcription — Swift menu-bar app with Whisper + ONNX"
  homepage "https://github.com/artback/trnscrb"
  url "https://github.com/artback/trnscrb/archive/refs/tags/v0.75.1.tar.gz"
  sha256 "CHANGE_ON_RELEASE"

  license "MIT"
  depends_on :macos
  depends_on "swift" => :build
  depends_on "python@3.12"
  depends_on "uv"

  # CT2 + ONNX runtimes (no Homebrew formula yet — pip wheels are the
  # canonical distribution path for these inference runtimes)
  resource "ctranslate2" do
    url "https://pypi.org/whl/ctranslate2/4.9.2/ctranslate2-4.9.2-py3-none-macosx_arm64.whl"
    sha256 "CHANGE_ON_RELEASE"
  end
  resource "onnxruntime" do
    url "https://pypi.org/whl/onnxruntime/1.23.0/onnxruntime-1.23.0-py3-none-macosx_arm64.whl"
    sha256 "CHANGE_ON_RELEASE"
  end

  def install
    # Install CT2 + ONNX runtimes into a temp venv so we can extract the dylibs
    # (Swift doesn't need Python, but the runtime libraries come from Python wheels)
    venv = buildpath.parent / "trnscrb-runtime-venv"
    python = formula_opt_bin("python@3.12") / "python3.12"

    system "uv", "venv", venv.to_s, "--python", python.to_s
    system "uv", "pip", "install",
           "--python", (venv / "bin" / "python").to_s,
           "--find-links", resource_staging_path,
           "ctranslate2",
           "onnxruntime"

    # Find the dylib paths
    ct2_dylib = (venv / "lib/python3.12/site-packages/ctranslate2.libs").glob("*.dylib").first
    onnx_dylib = (venv / "lib/python3.12/site-packages/onnxruntime/capi").glob("libonnxruntime*.dylib").first

    # Build Swift app in release mode
    cd "swift" do
      # Ensure the runtime libs are where the linker expects them
      Dir.mkdir("/tmp/trnscrb-build-libs") unless File.directory?("/tmp/trnscrb-build-libs")
      if ct2_dylib
        system "cp", ct2_dylib.to_s, "/tmp/trnscrb-build-libs/"
        system "ln", "-sf", File.basename(ct2_dylib.to_s), "/tmp/trnscrb-build-libs/libctranslate2-f05ccfd2.dylib"
      end
      if onnx_dylib
        system "cp", onnx_dylib.to_s, "/tmp/trnscrb-build-libs/"
        system "ln", "-sf", File.basename(onnx_dylib.to_s), "/tmp/trnscrb-build-libs/libonnxruntime.dylib"
      end
      system "swift", "build", "-c", "release",
              "-Xlinker", "-rpath", "/tmp/trnscrb-build-libs"
    end

    # Find the compiled binary
    binary = buildpath / "swift/.build/release/trnscrb"
    raise "trnscrb binary not found at #{binary}" unless binary.exist?

    # Create .app bundle
    app_path = prefix / "Trnscrb.app"
    (app_path / "Contents/MacOS").mkpath
    (app_path / "Contents/Resources").mkpath

    cp binary, app_path / "Contents/MacOS/Trnscrb"
    chmod 0755, app_path / "Contents/MacOS/Trnscrb"

    # Info.plist
    cp "swift/Info.plist", app_path / "Contents/Info.plist"

    # Entitlements
    cp "swift/entitlements.plist", app_path / "Contents/entitlements.plist"

    # Bundle the CT2 + ONNX dylibs in Resources
    (app_path / "Contents/Resources/libs").mkpath
    if ct2_dylib
      cp ct2_dylib, app_path / "Contents/Resources/libs/"
    end
    if onnx_dylib
      cp onnx_dylib, app_path / "Contents/Resources/libs/"
    end

    # Ad-hoc sign the .app with entitlements (Homebrew has no Developer ID)
    entitlements_file = app_path / "Contents/entitlements.plist"
    system "codesign", "--force", "--sign", "-",
                    "--entitlements", entitlements_file.to_s,
                    app_path.to_s

    # Install a CLI shim so `trnscrb` is on PATH
    bin.write_env_script app_path / "Contents/MacOS/Trnscrb", "TRNSCRB_APP_PATH" => app_path.to_s
  end

  def caveats
    <<~EOS
      First launch requires permissions — granted once each in
      System Settings → Privacy & Security, attributed to Trnscrb:

        Microphone              meetings and dictation
        Screen & System Audio   the other participants' audio
        Input Monitoring        the push-to-talk key
        Accessibility           typing dictation into your text box
        Automation              detecting a meeting tab in a browser

      After install:
        open #{prefix}/Trnscrb.app        # menu bar app
        trnscrb --help                    # CLI (if installed)

      Models:
        Download Whisper models to ~/.config/trnscrb/models/whisper/:
          huggingface-cli download ctranslate/whisper-tiny --local-dir ~/.config/trnscrb/models/whisper/tiny
    EOS
  end

  test do
    app = prefix / "Trnscrb.app"
    binary = app / "Contents/MacOS/Trnscrb"
    assert_predicate binary, :exist?
    assert_predicate binary, :executable?
    assert_match "Mach-O", shell_output("file #{binary}")
  end
end