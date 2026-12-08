class TrnscrbServer < Formula
  desc "Headless trnscrb transcription server — REST + MCP endpoints, no GUI"
  homepage "https://github.com/artback/trnscrb"
  url "https://github.com/artback/trnscrb/archive/refs/tags/v0.9.2.tar.gz"
  sha256 "5591fc6e7671446967a61a2d6b29ecc5b874bc09572c7e882ac07e1f0d75581b"
  license "MIT"
  head "https://github.com/artback/trnscrb.git", branch: "main"

  depends_on "unzip" => :build
  on_linux do
    # The toolchain's `swift` driver links against libncurses at load time.
    depends_on "ncurses" => :build
    # readelf drives the Swift-runtime closure trim; strip shrinks the
    # release binary (it ships debug info). Neither is the linker, so the
    # binutils env issue that ruled out ld.gold does not apply.
    depends_on "binutils" => :build
    # ar is not needed: the .deb's data.tar.xz member is lifted out by
    # the in-formula ar reader (extract_deb_data).
    # tar spawns xz as a child process for the data.tar.xz member.
    depends_on "xz" => :build
  end

  # Homebrew core has no `swift` formula, so the formula installs the
  # official swift.org toolchain from a pinned tarball. The Debian 12
  # build targets glibc 2.36 and runs on any distro with a newer glibc
  # (Ubuntu 24.04, Fedora, ...). x86_64 only for now.
  on_linux do
    resource "swift-toolchain" do
      url "https://download.swift.org/swift-6.0.3-release/debian12/swift-6.0.3-RELEASE/swift-6.0.3-RELEASE-debian12.tar.gz"
      sha256 "6f78203e4b0037c8ecfae89096433eb0ef198d20ae4b2ebfadf3c04209d2cde2"
    end

    # Build-time only: the toolchain's ld.lld loads the host's libxml2
    # (and its ICU) at link time. Homebrew's libxml2 keg is built
    # against a newer glibc than this toolchain supports, so pin
    # Debian 12's debs and lift the .so files out with ar + tar (no
    # package manager involved). The installed libraries are NOT the
    # keg's — the built binary resolves its runtime libs from its own
    # rpaths, and the Swift Foundation libs carry their ICU statically.
    resource "host-libxml2" do
      url "https://deb.debian.org/debian/pool/main/libx/libxml2/libxml2_2.9.14+dfsg-1.3~deb12u6_amd64.deb"
      sha256 "4460e39dda10a815881374217cde08474747cfa018358cd8612c14b390eff53b"
    end
    resource "host-libicu" do
      url "https://deb.debian.org/debian/pool/main/i/icu/libicu72_72.1-3+deb12u1_amd64.deb"
      sha256 "f7f6f99c6d7b025914df2447fc93e11d22c44c0c8bdd8b6f36691c9e7ddcef88"
    end
  end

  # CTranslate2 4.9.2 runtime, taken from the prebuilt binary wheel.
  # A wheel is just a zip — extracted with unzip, no Python involved.
  # The Swift binary links against the CT2 library bundled inside it.
  resource "ctranslate2" do
    on_macos do
      url "https://files.pythonhosted.org/packages/b6/76/fbf633ee7f0074794d61a936663d1ec6fccd3678dda65094eaccb6fde68f/ctranslate2-4.9.2-cp312-cp312-macosx_11_0_arm64.whl"
      sha256 "8992dd87d6cd61a07b1d5bf1c748313072e48a89984bb3393b8a835a5de2538f"
    end
    on_linux do
      url "https://files.pythonhosted.org/packages/f3/8c/7ad85332a24fb5c8a37f0cc308d5e663e6d49667069666c14bbe2a0844c3/ctranslate2-4.9.2-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
      sha256 "649808ad11c3c21b8fe6679b15a01960260c34f0e977d076222f0ec098dd2769"
    end
  end

  def install
    require "fileutils"

    # ── Swift toolchain: Xcode CLT on macOS, bundled tarball on Linux ─
    # Homebrew's superenv shims resolve a bare `swift` to a brew keg that
    # does not exist, so invoke the toolchain by absolute path.
    swift_bin = Pathname("/usr/bin/swift")
    if OS.linux?
      tc = nil
      resource("swift-toolchain").stage do
        # Homebrew chdirs into the tarball's single top-level dir, but
        # deletes the whole staging dir when this block ends — so move
        # the toolchain into buildpath (same /var/tmp tree, hence an
        # instant rename) before the block returns.
        tc = buildpath / "toolchain"
        FileUtils.mv(Pathname(Dir.pwd), tc)
      end
      ENV["PATH"] = "#{tc}/usr/bin:#{ENV["PATH"]}"
      # The superenv shims on the build PATH (ld, git, ...) exec brew's
      # Ruby and refuse to run unless HOMEBREW_RUBY_PATH is set in the
      # command's environment — which superenv does not pass through.
      ruby_path = Dir["#{HOMEBREW_REPOSITORY}/Library/Homebrew/vendor/portable-ruby/*/bin/ruby"].first
      ENV["HOMEBREW_RUBY_PATH"] = ruby_path if ruby_path
      # The toolchain's ld.lld links against the host's libxml2 (the
      # standard Debian/Ubuntu one; Homebrew's libxml2 is built against
      # a newer glibc than this toolchain supports). ncurses comes from
      # the brew keg.
      ENV["LD_LIBRARY_PATH"] = "#{Formula["ncurses"].opt_lib}:#{ENV["LD_LIBRARY_PATH"]}"
      swift_bin = tc / "usr/bin/swift"
    end

    # ── Extract the CT2 runtime from the wheel (a zip — no Python) ──
    whl_root = buildpath / "wheel"
    whl_root.mkpath
    resource("ctranslate2").stage do
      whl = Pathname(Dir.pwd).glob("*.whl").first
      raise "ctranslate2 wheel not found in staged resource" if whl.nil?
      system "unzip", "-q", "-o", whl.to_s, "-d", whl_root.to_s
    end

    # The linker looks for libctranslate2-f05ccfd2.so (the auditwheel
    # name from the wheel); hand it a dir containing exactly that.
    # Linux wheels carry the renamed .so under ctranslate2.libs/; the
    # macOS wheel bundles its dylib under ctranslate2/.dylibs/.
    link_dir = buildpath / "ct2-link"
    link_dir.mkpath
    ct2_main = whl_root.glob("ctranslate2.libs/libctranslate2*").first ||
               whl_root.glob("ctranslate2/.dylibs/libctranslate2*").first
    raise "ctranslate2 library not found in wheel" if ct2_main.nil?
    FileUtils.ln_s(ct2_main, link_dir / "libctranslate2-f05ccfd2.so")

    # ── Host libs the toolchain itself loads (ld.lld → libxml2) ──────
    if OS.linux?
      host_libs = buildpath / "host-libs"
      host_libs.mkpath
      [["host-libxml2", "libxml2.so.2*"],
       ["host-libicu", "libicu*.so.72*"]].each do |res_name, pattern|
        resource(res_name).stage do
          deb = Pathname(Dir.pwd).glob("*.deb").first
          raise "#{res_name} .deb not found in staged resource" if deb.nil?
          # Brew's binutils ld.gold refuses to run under the modified
          # environment the toolchain needs, so binutils cannot be a
          # build dependency — lift data.tar.xz out with a small ar
          # reader instead of `ar x`.
          File.binwrite("data.tar.xz", extract_deb_data(deb))
          system "tar", "xf", "data.tar.xz"
          Pathname(Dir.pwd).glob("**/x86_64-linux-gnu/#{pattern}").each do |f|
            host_libs.install(f)
          end
        end
      end
      ENV["LD_LIBRARY_PATH"] = "#{host_libs}:#{ENV["LD_LIBRARY_PATH"]}"
    end

    # ── Build ────────────────────────────────────────────────────────
    # Absolute paths: the resource `stage` blocks above change the cwd,
    # so relative paths are not reliable here.
    # Superenv points CC/CXX at a host C compiler (gcc on Linux), which
    # rejects the clang-only flags SwiftPM passes it — unset so the
    # toolchain's own clang is used.
    ENV.delete("CC")
    ENV.delete("CXX")
    # Superenv also adds brew's gcc lib dir to HOMEBREW_LIBRARY_PATHS
    # (HOMEBREW_CC=gcc-16); the ld shims inject it as -L into every link,
    # so -lstdc++ resolves to brew's libstdc++.so — built against glibc
    # 2.38, which this glibc-2.36 host cannot satisfy. The binary targets
    # the host, so link against the host's C++ runtime instead.
    ENV.delete("HOMEBREW_LIBRARY_PATHS")
    # Superenv's HOMEBREW_RPATH_PATHS (the keg's lib, brew's gcc lib dir,
    # and the prefix's lib) is injected as -rpath entries by the ld shims;
    # the gcc one makes the binary load a libstdc++.so.6 built against
    # glibc 2.38. The binary is self-contained via the rpaths set at
    # link time, so drop the whole set.
    ENV.delete("HOMEBREW_RPATH_PATHS")
    ENV["TRNSCRB_CT2_LIB_DIR"] = link_dir.to_s
    swift_dir = buildpath / "swift"
    # The rpaths to the bundled runtimes are set at link time: the
    # toolchain is deleted after the build, and the brew patchelf keg
    # cannot run on this host (its binary needs a newer glibc).
    rpath_flags = if OS.linux?
      %w[-Xlinker -rpath -Xlinker $ORIGIN/../lib/trnscrb
         -Xlinker -rpath -Xlinker $ORIGIN/../lib/trnscrb/swift]
    else
      []
    end
    Dir.chdir(swift_dir) do
      system swift_bin.to_s, "build", "-c", "release", "--product", "trnscrb-server", *rpath_flags
    end
    bin.install swift_dir / ".build/release/trnscrb-server"

    # ── Install the CT2 runtime next to the binary ───────────────────
    # (the manylinux wheel also carries the libgomp the CT2 lib needs)
    lib_dir = lib / "trnscrb"
    lib_dir.mkpath
    ct2_files = whl_root.glob("ctranslate2.libs/*").select(&:file?)
    if OS.linux?
      lib_dir.install(*ct2_files)
      # The Swift runtime (libswiftCore.so & co): the toolchain is gone
      # after the build, so bundle it in the keg. Install only the libs
      # the binary actually reaches — the pinned toolchain ships ~27
      # (87MB: XCTest, Differentiation, RemoteMirror, ...) and the
      # server's closure is ~13 of them.
      swift_src = tc / "usr/lib/swift/linux"
      available = swift_src.glob("*.so*").map(&:to_s)
      readelf = Formula["binutils"].opt_bin / "readelf"
      needed = lambda do |path|
        `#{readelf} -d #{path} 2>/dev/null`
                   .scan(/\(NEEDED\)\s+Shared library: \[([^\]]+)\]/)
                   .flatten
      end
      closure = []
      # brew's install moves (FileUtils.mv) the built binary into the keg,
      # so seed the closure from the installed copy.
      queue = [(bin / "trnscrb-server").to_s]
      until queue.empty?
        path = queue.shift
        next if closure.include?(path)
        closure << path
        needed.call(path).each do |name|
          hit = available.find { |a| File.basename(a) == name }
          queue << hit if hit
        end
      end
      swift_lib_dir = lib_dir / "swift"
      swift_lib_dir.mkpath
      swift_lib_dir.install(*closure & available)
      # The release binary ships its debug sections (~20MB); the
      # toolchain carries no llvm-strip, so use binutils' (the env
      # issue that ruled out its ld does not apply to a pure ELF edit).
      system (Formula["binutils"].opt_bin / "strip").to_s,
             "-s", (bin / "trnscrb-server").to_s
    else
      # The app's binary is rewritten to @rpath/libctranslate2.dylib,
      # so install the CT2 dylib under that exact name.
      others = ct2_files.reject { |f| f == ct2_main }
      lib_dir.install(*others)
      lib_dir.install(ct2_main => "libctranslate2.dylib")
    end

    # ── Make the runtime resolvable from the installed binary ────────
    # (the Linux rpaths were set at link time, above)
    binary = bin / "trnscrb-server"
    unless OS.linux?
      # macOS: rewrite the CT2 load command to an @rpath reference and
      # add an rpath to the installed libs.
      deps = shell_output("otool -L #{binary}").lines.map(&:strip).drop(1)
      ct2_dep = deps.find { |d| d.include?("ctranslate2") }
      if ct2_dep
        system "install_name_tool", "-change", ct2_dep,
               "@rpath/libctranslate2.dylib", binary.to_s
      end
      system "install_name_tool", "-add_rpath",
             "@executable_path/../lib/trnscrb", binary.to_s
    end
  end

  # A .deb is a thin ar archive, but dpkg's ar variant uses 60-byte
  # member headers (name 16, mtime 12, uid 6, gid 6, mode 8, size 10,
  # magic 2) rather than binutils' 68-byte ones. Lifts the data.tar.xz
  # member without needing binutils' ar.
  def extract_deb_data(deb)
    File.open(deb.to_s, "rb") do |f|
      raise "not a .deb: #{deb}" unless f.read(8) == "!<arch>\n"
      loop do
        hdr = f.read(60)
        break if hdr.nil?
        name = hdr[0, 16].strip.delete_suffix("/")
        raise "bad ar magic in #{deb}" unless hdr[58, 2] == "`\n"
        size = hdr[48, 10].to_i
        data = f.read(size)
        f.read(1) if size.odd?
        return data if name == "data.tar.xz"
      end
    end
    raise "data.tar.xz not found in #{deb}"
  end

  def caveats
    <<~EOS
      trnscrb-server requires a bearer token:
        trnscrb-server --token secret      (or TRNSCRB_SERVER_TOKEN)

      Whisper models go to ~/.config/trnscrb/models/whisper/
      (see https://github.com/artback/trnscrb — swift/Scripts/models/setup.sh)
    EOS
  end

  test do
    assert_predicate bin / "trnscrb-server", :executable?
    # Match the usage line itself: a loader failure also mentions the
    # binary name (in its error) and must not count as a pass.
    assert_match /Usage: trnscrb-server/, shell_output("#{bin}/trnscrb-server --help 2>&1")
  end
end