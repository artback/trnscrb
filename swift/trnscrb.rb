class Trnscrb < Formula
  desc "Local meeting transcription — Swift menu bar app with Whisper + ONNX"
  homepage "https://github.com/artback/trnscrb"
  url "https://github.com/artback/trnscrb/archive/refs/tags/v0.9.2.tar.gz"
  sha256 "5591fc6e7671446967a61a2d6b29ecc5b874bc09572c7e882ac07e1f0d75581b"
  license "MIT"
  head "https://github.com/artback/trnscrb.git", branch: "main"

  depends_on :macos
  depends_on "unzip" => :build

  # CTranslate2 4.9.2 runtime, taken from the prebuilt binary wheel.
  # A wheel is just a zip — extracted with unzip, no Python involved.
  # The Swift binary links against the CT2 dylib bundled inside it.
  resource "ctranslate2" do
    url "https://files.pythonhosted.org/packages/b6/76/fbf633ee7f0074794d61a936663d1ec6fccd3678dda65094eaccb6fde68f/ctranslate2-4.9.2-cp312-cp312-macosx_11_0_arm64.whl"
    sha256 "8992dd87d6cd61a07b1d5bf1c748313072e48a89984bb3393b8a835a5de2538f"
  end

  # ONNX Runtime — optional runtime dependency, dlopen'd at run time for
  # diarization; the app degrades gracefully when it is missing.
  # ORT 1.32 = C API v32; the shim needs >= 31.
  resource "onnxruntime" do
    url "https://files.pythonhosted.org/packages/6f/a4/480cd367bc135dd9951c89d461cc6af6be9302cd2ce91e231f6cb0e7ee1b/onnxruntime-1.32.0-cp312-cp312-macosx_14_0_arm64.whl"
    sha256 "d52510bbbcc880c13b826f7d75cdf33ac5cf0bb864d960000fc29ce73f0cb83e"
  end

  def install
    # Swift toolchain: the Xcode Command Line Tools (install with
    # `xcode-select --install` if `swift` is missing).
    #
    # Extract the runtimes from the wheels (zip files — no Python).
    lib_dir = buildpath / "runtime-libs"
    lib_dir.mkpath
    %w[ctranslate2 onnxruntime].each do |name|
      resource(name).stage do
        whl = Pathname(Dir.pwd).glob("*.whl").first
        raise "#{name} wheel not found in staged resource" if whl.nil?
        system "unzip", "-q", "-o", whl.to_s, "-d", lib_dir.to_s
      end
    end

    # The linker looks for libctranslate2-f05ccfd2.so (the auditwheel
    # name from the wheel); hand it a dir containing exactly that.
    # Linux wheels carry the renamed .so under ctranslate2.libs/; the
    # macOS wheel bundles its dylib under ctranslate2/.dylibs/.
    link_dir = buildpath / "ct2-link"
    link_dir.mkpath
    ct2_main = lib_dir.glob("ctranslate2.libs/libctranslate2*").first ||
               lib_dir.glob("ctranslate2/.dylibs/libctranslate2*").first
    raise "ctranslate2 library not found in wheel" if ct2_main.nil?
    require "fileutils"
    FileUtils.ln_s(ct2_main, link_dir / "libctranslate2-f05ccfd2.so")

    ENV["TRNSCRB_CT2_LIB_DIR"] = link_dir.to_s
    ENV["TRNSCRB_RUNTIME_LIBS"] = lib_dir.to_s
    # build-app.sh: swift build, .app bundle, dylib bundling,
    # install-name rewrites, ad-hoc codesign.
    # Absolute paths: the resource `stage` blocks above change the cwd.
    swift_dir = buildpath / "swift"
    system "zsh", (swift_dir / "build-app.sh").to_s

    system "cp", "-R", (swift_dir / "build/Trnscrb.app").to_s, prefix.to_s
    bin.write "exec open #{(prefix / "Trnscrb.app").to_s}\n"
  end

  def caveats
    <<~EOS
      First launch requires permissions, granted once each in
      System Settings → Privacy & Security, attributed to Trnscrb:

        Microphone              meetings and dictation
        Screen & System Audio   the other participants' audio
        Input Monitoring        the push-to-talk key
        Accessibility           typing dictation into your text box
        Automation              detecting a meeting tab in a browser

      After install:
        open #{prefix}/Trnscrb.app

      Whisper models go to ~/.config/trnscrb/models/whisper/
      (see https://github.com/artback/trnscrb — swift/Scripts/models/setup.sh)
    EOS
  end

  test do
    binary = prefix / "Trnscrb.app" / "Contents" / "MacOS" / "Trnscrb"
    assert_predicate binary, :executable?
    assert_match "Mach-O", shell_output("file #{binary}")
  end
end