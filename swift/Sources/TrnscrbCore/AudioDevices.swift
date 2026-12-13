#if os(macOS)
import CoreAudio
#endif
import Foundation

/// One audio input device, as reported to `trnscrb devices`.
public struct AudioInputDevice: Sendable {
    public let index: Int
    public let name: String
    public let channels: Int
}

#if os(macOS)
/// CoreAudio enumeration of the devices that actually have input streams.
///
/// AVAudioEngine cannot list devices, and AVAudioSession does not exist on
/// macOS, so this walks `kAudioHardwarePropertyDevices` and keeps only the
/// devices whose input stream configuration has at least one channel.
public enum AudioDevices {
    public static func inputDevices() -> [AudioInputDevice] {
        let system = AudioObjectID(kAudioObjectSystemObject)
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)

        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(system, &address, 0, nil, &size) == noErr,
              size > 0 else { return [] }

        let count = Int(size) / MemoryLayout<AudioDeviceID>.size
        var ids = [AudioDeviceID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(system, &address, 0, nil, &size, &ids) == noErr else {
            return []
        }

        var devices: [AudioInputDevice] = []
        for id in ids {
            let channels = inputChannels(id)
            guard channels > 0 else { continue }
            devices.append(AudioInputDevice(
                index: devices.count,
                name: deviceName(id),
                channels: channels))
        }
        return devices
    }

    private static func inputChannels(_ id: AudioDeviceID) -> Int {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamConfiguration,
            mScope: kAudioObjectPropertyScopeInput,
            mElement: kAudioObjectPropertyElementMain)

        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(id, &address, 0, nil, &size) == noErr,
              size > 0 else { return 0 }

        let raw = UnsafeMutableRawPointer.allocate(
            byteCount: Int(size), alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { raw.deallocate() }

        guard AudioObjectGetPropertyData(id, &address, 0, nil, &size, raw) == noErr else {
            return 0
        }
        let buffers = UnsafeMutableAudioBufferListPointer(
            raw.assumingMemoryBound(to: AudioBufferList.self))
        return buffers.reduce(0) { $0 + Int($1.mNumberChannels) }
    }

    private static func deviceName(_ id: AudioDeviceID) -> String {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioObjectPropertyName,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)

        var name: CFString = "" as CFString
        var size = UInt32(MemoryLayout<CFString>.size)
        let status = withUnsafeMutablePointer(to: &name) { pointer in
            AudioObjectGetPropertyData(id, &address, 0, nil, &size, pointer)
        }
        return status == noErr ? (name as String) : "Device \(id)"
    }
}
#else
/// Linux stub — no CoreAudio.
public enum AudioDevices {
    public static func inputDevices() -> [AudioInputDevice] { [] }
}
#endif
