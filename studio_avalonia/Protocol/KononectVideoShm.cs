using System;
using System.Diagnostics;
using System.IO.MemoryMappedFiles;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;

namespace KononectStudioHw.Protocol;

/// <summary>
/// Binary ABI header for the lock-free cross-process shared-memory video ring buffer (<c>Local\KononectVideoShmV1</c>).
/// Designed for 1-copy GPU presentation: capture/Python/C++ writes directly into an inactive ring slot,
/// publishes <see cref="ActiveSlot"/> and <see cref="FrameSeq"/> atomically, and Avalonia wraps the active
/// slot's raw unmanaged pointer directly in an <c>SKPixmap</c> (0 CPU copies) for single-copy DMA upload to GPU VRAM.
/// </summary>
[StructLayout(LayoutKind.Explicit, Size = 192)]
public struct KononectShmHeader
{
    public const uint ExpectedMagic = 0x564E4F4Bu; // "KONV" little-endian
    public const uint ExpectedVersion = 1u;
    public const uint ColorFormatBgra8888 = 0u;
    public const uint ColorFormatRgba8888 = 1u;
    public const uint DepthFormatUInt16Mm = 0u;

    // Cache line 0 (bytes 0..63): immutable geometry & layout metadata
    [FieldOffset(0)] public uint Magic;
    [FieldOffset(4)] public uint Version;
    [FieldOffset(8)] public int Width;
    [FieldOffset(12)] public int Height;
    [FieldOffset(16)] public uint ColorFormat;
    [FieldOffset(20)] public uint DepthFormat;
    [FieldOffset(24)] public int SlotCount;
    [FieldOffset(28)] public int SlotStrideBytes;
    [FieldOffset(32)] public int ColorOffsetBytes;
    [FieldOffset(36)] public int DepthOffsetBytes;
    [FieldOffset(40)] public int SkeletonOffsetBytes;
    [FieldOffset(44)] public int ColorRowBytes;
    [FieldOffset(48)] public int DepthRowBytes;
    [FieldOffset(52)] public int HeaderBytes;
    [FieldOffset(56)] public int DCol;
    [FieldOffset(60)] public int Reserved0;

    // Cache line 1 (bytes 64..127): atomic lock-free synchronization & frame telemetry
    [FieldOffset(64)] public long FrameSeq;
    [FieldOffset(72)] public long TimestampUs;
    [FieldOffset(80)] public int ActiveSlot;
    [FieldOffset(84)] public int ReaderPinnedSlot;
    [FieldOffset(88)] public int SkeletonActive;
    [FieldOffset(92)] public int SkeletonJointCount;
    [FieldOffset(96)] public float ZMinMeters;
    [FieldOffset(100)] public float ZMaxMeters;
    [FieldOffset(104)] public float SourceFps;
    [FieldOffset(108)] public int ProducerPid;

    // Cache line 2 (bytes 128..191): Kinect stereo calibration intrinsics & extrinsics
    [FieldOffset(128)] public float FxIr;
    [FieldOffset(132)] public float FyIr;
    [FieldOffset(136)] public float CxIr;
    [FieldOffset(140)] public float CyIr;
    [FieldOffset(144)] public float FxRgb;
    [FieldOffset(148)] public float FyRgb;
    [FieldOffset(152)] public float CxRgb;
    [FieldOffset(156)] public float CyRgb;
    [FieldOffset(160)] public float TxIrToRgb;
    [FieldOffset(164)] public float TyIrToRgb;
    [FieldOffset(168)] public float TzIrToRgb;
    [FieldOffset(172)] public float ValidDepthPct;
}

/// <summary>
/// Per-joint 2D+3D skeleton payload (24 bytes, matches Kononect's 20-joint skeleton).
/// </summary>
[StructLayout(LayoutKind.Sequential, Pack = 4)]
public struct KononectSkeletonJoint
{
    public float X;
    public float Y;
    public float Z;
    public float U;
    public float V;
    public int State; // 0 = Unseen, 1 = Visible, 2 = Occluded, 3 = Predicted
}

/// <summary>
/// Zero-copy view pointing directly into a pinned shared-memory ring slot.
/// </summary>
public readonly struct ShmFrameView
{
    public readonly long FrameSeq;
    public readonly long TimestampUs;
    public readonly int SlotIndex;
    public readonly int Width;
    public readonly int Height;
    public readonly IntPtr ColorPtr;
    public readonly int ColorRowBytes;
    public readonly uint ColorFormat;
    public readonly IntPtr DepthPtr;
    public readonly int DepthRowBytes;
    public readonly IntPtr SkeletonPtr;
    public readonly int SkeletonJointCount;
    public readonly bool SkeletonActive;
    public readonly int DCol;
    public readonly float SourceFps;
    public readonly float FxIr, FyIr, CxIr, CyIr;
    public readonly float FxRgb, FyRgb, CxRgb, CyRgb;
    public readonly float TxIrToRgb, TyIrToRgb, TzIrToRgb;

    public ShmFrameView(
        long frameSeq,
        long timestampUs,
        int slotIndex,
        int width,
        int height,
        IntPtr colorPtr,
        int colorRowBytes,
        uint colorFormat,
        IntPtr depthPtr,
        int depthRowBytes,
        IntPtr skeletonPtr,
        int skeletonJointCount,
        bool skeletonActive,
        int dCol,
        float sourceFps,
        float fxIr, float fyIr, float cxIr, float cyIr,
        float fxRgb, float fyRgb, float cxRgb, float cyRgb,
        float tx, float ty, float tz)
    {
        FrameSeq = frameSeq;
        TimestampUs = timestampUs;
        SlotIndex = slotIndex;
        Width = width;
        Height = height;
        ColorPtr = colorPtr;
        ColorRowBytes = colorRowBytes;
        ColorFormat = colorFormat;
        DepthPtr = depthPtr;
        DepthRowBytes = depthRowBytes;
        SkeletonPtr = skeletonPtr;
        SkeletonJointCount = skeletonJointCount;
        SkeletonActive = skeletonActive;
        DCol = dCol;
        SourceFps = sourceFps;
        FxIr = fxIr;
        FyIr = fyIr;
        CxIr = cxIr;
        CyIr = cyIr;
        FxRgb = fxRgb;
        FyRgb = fyRgb;
        CxRgb = cxRgb;
        CyRgb = cyRgb;
        TxIrToRgb = tx;
        TyIrToRgb = ty;
        TzIrToRgb = tz;
    }
}

/// <summary>
/// Lock-free triple-buffered (or double-buffered) Windows shared-memory channel (<c>Local\KononectVideoShmV1</c>).
/// Supports both cross-process streaming (Python/C++ producer -> Avalonia GPU viewer) and in-process zero-copy access.
/// </summary>
public sealed unsafe class KononectVideoShmChannel : IDisposable
{
    public const string DefaultMapName = @"Local\KononectVideoShmV1";
    public const int DefaultWidth = 640;
    public const int DefaultHeight = 480;
    public const int DefaultSlotCount = 3; // Triple-buffered: writer never collides with reader's DMA-pinned slot
    public const int MaxJoints = 20;

    // Exact 17 anatomical edges of Kononect's 20-joint 3D skeleton (from kononect/studio.py)
    public static readonly (int A, int B)[] SkeletonEdges =
    {
        (18, 19), (19, 17), (17, 0),
        (17, 5), (5, 7), (7, 9),
        (17, 6), (6, 8), (8, 10),
        (18, 11), (11, 13), (13, 15),
        (18, 12), (12, 14), (14, 16),
        (5, 6), (11, 12),
    };

    private readonly MemoryMappedFile _mmf;
    private readonly MemoryMappedViewAccessor _accessor;
    private byte* _basePtr;
    private bool _pointerAcquired;
    private bool _disposed;

    public string MapName { get; }
    public long TotalBytes { get; }
    public int Width { get; }
    public int Height { get; }
    public int SlotCount { get; }
    public int SlotStrideBytes { get; }

    public KononectVideoShmChannel(
        string mapName = DefaultMapName,
        int width = DefaultWidth,
        int height = DefaultHeight,
        int slotCount = DefaultSlotCount,
        bool initializeHeader = true)
    {
        if (slotCount < 2 || slotCount > 4)
        {
            throw new ArgumentOutOfRangeException(nameof(slotCount), "SlotCount must be 2..4.");
        }

        MapName = mapName;
        Width = width;
        Height = height;
        SlotCount = slotCount;

        int headerBytes = Align64(sizeof(KononectShmHeader));
        int colorRowBytes = width * 4;
        int colorBytes = colorRowBytes * height;
        int depthRowBytes = width * 2;
        int depthBytes = depthRowBytes * height;
        int skeletonBytes = MaxJoints * sizeof(KononectSkeletonJoint);

        int colorOff = 0;
        int depthOff = Align64(colorOff + colorBytes);
        int skelOff = Align64(depthOff + depthBytes);
        SlotStrideBytes = Align64(skelOff + skeletonBytes);
        TotalBytes = headerBytes + (long)slotCount * SlotStrideBytes;

        _mmf = MemoryMappedFile.CreateOrOpen(mapName, TotalBytes, MemoryMappedFileAccess.ReadWrite);
        _accessor = _mmf.CreateViewAccessor(0, TotalBytes, MemoryMappedFileAccess.ReadWrite);
        _accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref _basePtr);
        _pointerAcquired = true;

        var hdr = HeaderPtr;
        if (initializeHeader || hdr->Magic != KononectShmHeader.ExpectedMagic || hdr->Version != KononectShmHeader.ExpectedVersion)
        {
            Unsafe.InitBlockUnaligned(hdr, 0, (uint)headerBytes);
            hdr->Magic = KononectShmHeader.ExpectedMagic;
            hdr->Version = KononectShmHeader.ExpectedVersion;
            hdr->Width = width;
            hdr->Height = height;
            hdr->ColorFormat = KononectShmHeader.ColorFormatBgra8888;
            hdr->DepthFormat = KononectShmHeader.DepthFormatUInt16Mm;
            hdr->SlotCount = slotCount;
            hdr->SlotStrideBytes = SlotStrideBytes;
            hdr->ColorOffsetBytes = colorOff;
            hdr->DepthOffsetBytes = depthOff;
            hdr->SkeletonOffsetBytes = skelOff;
            hdr->ColorRowBytes = colorRowBytes;
            hdr->DepthRowBytes = depthRowBytes;
            hdr->HeaderBytes = headerBytes;
            hdr->DCol = 0;
            hdr->FrameSeq = 0;
            hdr->ActiveSlot = 0;
            hdr->ReaderPinnedSlot = -1;
            hdr->SkeletonActive = 0;
            hdr->SkeletonJointCount = MaxJoints;
            hdr->ZMinMeters = 0.40f;
            hdr->ZMaxMeters = 4.50f;
            hdr->SourceFps = 0f;
            hdr->ProducerPid = Environment.ProcessId;

            // Default Xbox 360 Kinect 1473 calibrated intrinsics/extrinsics (from kinect_turbo_capture.py)
            hdr->FxIr = 594.2143f;
            hdr->FyIr = 591.0405f;
            hdr->CxIr = 339.3078f;
            hdr->CyIr = 242.7391f;
            hdr->FxRgb = 529.2151f;
            hdr->FyRgb = 525.5639f;
            hdr->CxRgb = 328.9427f;
            hdr->CyRgb = 236.0f;
            hdr->TxIrToRgb = 0.0254f;
            hdr->TyIrToRgb = -0.0007f;
            hdr->TzIrToRgb = -0.0040f;
            Thread.MemoryBarrier();
        }
    }

    private KononectShmHeader* HeaderPtr => (KononectShmHeader*)_basePtr;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Align64(int value) => (value + 63) & ~63;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private byte* GetSlotBase(int slotIndex)
    {
        var hdr = HeaderPtr;
        return _basePtr + hdr->HeaderBytes + (long)slotIndex * hdr->SlotStrideBytes;
    }

    public long CurrentFrameSeq => Volatile.Read(ref HeaderPtr->FrameSeq);

    /// <summary>
    /// Selects a free writable slot that is neither currently published nor pinned by the GPU uploader.
    /// </summary>
    public int AcquireWriteSlot(out byte* colorPtr, out ushort* depthPtr, out KononectSkeletonJoint* skeletonPtr)
    {
        var hdr = HeaderPtr;
        int active = Volatile.Read(ref hdr->ActiveSlot);
        int pinned = Volatile.Read(ref hdr->ReaderPinnedSlot);
        int count = hdr->SlotCount;

        int next = (active + 1) % count;
        if (count >= 3 && next == pinned)
        {
            next = (next + 1) % count;
        }

        byte* slotBase = GetSlotBase(next);
        colorPtr = slotBase + hdr->ColorOffsetBytes;
        depthPtr = (ushort*)(slotBase + hdr->DepthOffsetBytes);
        skeletonPtr = (KononectSkeletonJoint*)(slotBase + hdr->SkeletonOffsetBytes);
        return next;
    }

    /// <summary>
    /// Publishes a completed write slot atomically (release semantics).
    /// </summary>
    public long PublishWriteSlot(
        int slotIndex,
        long timestampUs,
        float sourceFps,
        bool skeletonActive,
        int dCol = 0)
    {
        var hdr = HeaderPtr;
        hdr->TimestampUs = timestampUs;
        hdr->SourceFps = sourceFps;
        hdr->SkeletonActive = skeletonActive ? 1 : 0;
        hdr->DCol = dCol;
        Thread.MemoryBarrier();
        Volatile.Write(ref hdr->ActiveSlot, slotIndex);
        return Interlocked.Increment(ref hdr->FrameSeq);
    }

    /// <summary>
    /// Lock-free zero-copy acquire of the latest completed frame slot.
    /// Call <see cref="ReleaseReadSlot"/> immediately after GPU texture DMA completes.
    /// </summary>
    public bool TryAcquireReadFrame(out ShmFrameView frame)
    {
        if (_disposed || _basePtr == null)
        {
            frame = default;
            return false;
        }

        var hdr = HeaderPtr;
        if (hdr->Magic != KononectShmHeader.ExpectedMagic || hdr->Version != KononectShmHeader.ExpectedVersion)
        {
            frame = default;
            return false;
        }

        long seq = Volatile.Read(ref hdr->FrameSeq);
        if (seq <= 0)
        {
            frame = default;
            return false;
        }

        int slot = Volatile.Read(ref hdr->ActiveSlot);
        if ((uint)slot >= (uint)hdr->SlotCount)
        {
            frame = default;
            return false;
        }

        // Pin this slot while GPU DMA upload runs so a triple-buffered producer never overwrites it
        Volatile.Write(ref hdr->ReaderPinnedSlot, slot);
        Thread.MemoryBarrier();

        // Re-read ActiveSlot once in case writer flipped right before we wrote ReaderPinnedSlot
        int slotConfirm = Volatile.Read(ref hdr->ActiveSlot);
        if (slotConfirm != slot && (uint)slotConfirm < (uint)hdr->SlotCount)
        {
            slot = slotConfirm;
            Volatile.Write(ref hdr->ReaderPinnedSlot, slot);
            Thread.MemoryBarrier();
            seq = Volatile.Read(ref hdr->FrameSeq);
        }

        byte* slotBase = GetSlotBase(slot);
        frame = new ShmFrameView(
            frameSeq: seq,
            timestampUs: Volatile.Read(ref hdr->TimestampUs),
            slotIndex: slot,
            width: hdr->Width,
            height: hdr->Height,
            colorPtr: (IntPtr)(slotBase + hdr->ColorOffsetBytes),
            colorRowBytes: hdr->ColorRowBytes,
            colorFormat: hdr->ColorFormat,
            depthPtr: (IntPtr)(slotBase + hdr->DepthOffsetBytes),
            depthRowBytes: hdr->DepthRowBytes,
            skeletonPtr: (IntPtr)(slotBase + hdr->SkeletonOffsetBytes),
            skeletonJointCount: hdr->SkeletonJointCount,
            skeletonActive: Volatile.Read(ref hdr->SkeletonActive) != 0,
            dCol: hdr->DCol,
            sourceFps: hdr->SourceFps,
            fxIr: hdr->FxIr,
            fyIr: hdr->FyIr,
            cxIr: hdr->CxIr,
            cyIr: hdr->CyIr,
            fxRgb: hdr->FxRgb,
            fyRgb: hdr->FyRgb,
            cxRgb: hdr->CxRgb,
            cyRgb: hdr->CyRgb,
            tx: hdr->TxIrToRgb,
            ty: hdr->TyIrToRgb,
            tz: hdr->TzIrToRgb);
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void ReleaseReadSlot()
    {
        if (!_disposed && _basePtr != null)
        {
            Volatile.Write(ref HeaderPtr->ReaderPinnedSlot, -1);
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        if (_pointerAcquired)
        {
            _accessor.SafeMemoryMappedViewHandle.ReleasePointer();
            _basePtr = null;
            _pointerAcquired = false;
        }
        _accessor.Dispose();
        _mmf.Dispose();
    }
}

/// <summary>
/// High-speed 120 Hz synthetic 640x480 RGB-D + 20-joint skeleton stress producer writing directly
/// into <see cref="KononectVideoShmChannel"/> with zero per-frame managed heap allocations.
/// </summary>
public sealed unsafe class SyntheticRgbdProducer : IDisposable
{
    private readonly KononectVideoShmChannel _channel;
    private readonly int _width;
    private readonly int _height;
    private readonly uint[] _baseBgColor;
    private readonly ushort[] _baseBgDepth;
    private Thread? _worker;
    private volatile bool _running;
    private volatile int _targetHz = 120;
    private double _measuredFps;

    public double MeasuredFps => Volatile.Read(ref _measuredFps);

    public int TargetHz
    {
        get => _targetHz;
        set => _targetHz = Math.Clamp(value, 15, 240);
    }

    public SyntheticRgbdProducer(KononectVideoShmChannel channel, int targetHz = 120)
    {
        _channel = channel;
        _width = channel.Width;
        _height = channel.Height;
        _targetHz = targetHz;

        // Precompute static studio room background (wall + slanted floor + test grid) once
        _baseBgColor = new uint[_width * _height];
        _baseBgDepth = new ushort[_width * _height];
        BuildStaticBackdrop();
    }

    private void BuildStaticBackdrop()
    {
        for (int y = 0; y < _height; y++)
        {
            float ny = (float)y / _height;
            int rowOff = y * _width;
            bool isFloor = y > 325;
            ushort floorDepthMm = isFloor
                ? (ushort)Math.Clamp((int)(4150f - (y - 325) * 14.5f), 1450, 4200)
                : (ushort)Math.Clamp((int)(3850f + MathF.Sin(ny * 3.14159f) * 260f), 3200, 4350);

            for (int x = 0; x < _width; x++)
            {
                bool grid = ((x & 31) == 0) || ((y & 31) == 0);
                byte r, g, b;
                if (isFloor)
                {
                    bool checker = (((x >> 5) + (y >> 5)) & 1) == 0;
                    b = (byte)(checker ? 44 : 30);
                    g = (byte)(checker ? 38 : 26);
                    r = (byte)(checker ? 34 : 24);
                }
                else
                {
                    b = (byte)(grid ? 66 : 36 + (x * 18) / _width);
                    g = (byte)(grid ? 58 : 30 + (y * 14) / _height);
                    r = (byte)(grid ? 52 : 24 + ((x + y) * 12) / (_width + _height));
                }

                // Subtle RGB calibration color strip along top 14 px
                if (y < 14)
                {
                    int band = (x * 6) / _width;
                    (r, g, b) = band switch
                    {
                        0 => ((byte)88, (byte)213, (byte)168),  // Kononect mint
                        1 => ((byte)64, (byte)165, (byte)245),  // Azure
                        2 => ((byte)245, (byte)185, (byte)66),  // Amber
                        3 => ((byte)235, (byte)87, (byte)110),  // Coral
                        4 => ((byte)170, (byte)120, (byte)245), // Violet
                        _ => ((byte)220, (byte)230, (byte)240), // Ice
                    };
                }

                // BGRA8888 little-endian packed uint32: B | (G<<8) | (R<<16) | (A<<24)
                _baseBgColor[rowOff + x] = (uint)(b | (g << 8) | (r << 16) | (255 << 24));
                _baseBgDepth[rowOff + x] = (ushort)(floorDepthMm + ((x - _width / 2) * (x - _width / 2)) / 380);
            }
        }
    }

    public void Start()
    {
        if (_running)
        {
            return;
        }
        _running = true;
        _worker = new Thread(ProducerLoop)
        {
            Name = "KononectSynthetic120HzProducer",
            IsBackground = true,
            Priority = ThreadPriority.AboveNormal,
        };
        _worker.Start();
    }

    public void Stop()
    {
        _running = false;
        _worker?.Join(500);
        _worker = null;
    }

    /// <summary>
    /// Generates one complete 640x480 BGRA8888 + uint16-mm Depth + 20-joint skeleton frame directly into SHM.
    /// </summary>
    public long WriteSingleFrame(double phaseSec, float reportedFps = 120f)
    {
        int slot = _channel.AcquireWriteSlot(out byte* colorPtr, out ushort* depthPtr, out KononectSkeletonJoint* skelPtr);

        // Fast bulk copy of static backdrop into inactive SHM slot
        fixed (uint* srcC = _baseBgColor)
        fixed (ushort* srcD = _baseBgDepth)
        {
            Buffer.MemoryCopy(srcC, colorPtr, (long)_width * _height * 4, (long)_width * _height * 4);
            Buffer.MemoryCopy(srcD, depthPtr, (long)_width * _height * 2, (long)_width * _height * 2);
        }

        uint* dstC = (uint*)colorPtr;
        float swayX = MathF.Sin((float)(phaseSec * 1.45)) * 78f;
        float swayZ = 1.95f + MathF.Cos((float)(phaseSec * 0.95)) * 0.45f;
        float waveL = MathF.Sin((float)(phaseSec * 3.1)) * 0.55f;
        float waveR = MathF.Cos((float)(phaseSec * 2.6)) * 0.45f;

        float cx = _width * 0.5f + swayX;
        float cy = 225f + MathF.Sin((float)(phaseSec * 2.1)) * 10f;
        ushort torsoMm = (ushort)Math.Clamp((int)(swayZ * 1000f), 650, 3900);

        // Draw animated foreground 3D torso capsule + head sphere + orbiting depth-calibration orb
        DrawSphere(dstC, depthPtr, cx, cy - 95f, 34f, (ushort)(torsoMm - 90), 0xFFE6C8B2u, addShadowHole: true); // Head
        DrawCapsule(dstC, depthPtr, cx, cy - 55f, cx, cy + 75f, 44f, torsoMm, 0xFF58D5A8u, addShadowHole: true); // Torso

        // Left & right arms
        float lHandX = cx - 95f - MathF.Sin(waveL) * 28f;
        float lHandY = cy - 45f - MathF.Cos(waveL) * 48f;
        float rHandX = cx + 95f + MathF.Sin(waveR) * 26f;
        float rHandY = cy + 15f - MathF.Cos(waveR) * 38f;
        DrawCapsule(dstC, depthPtr, cx - 42f, cy - 42f, lHandX, lHandY, 16f, (ushort)(torsoMm - 180), 0xFF74C0FCu, addShadowHole: false);
        DrawCapsule(dstC, depthPtr, cx + 42f, cy - 42f, rHandX, rHandY, 16f, (ushort)(torsoMm - 140), 0xFFFFB86Cu, addShadowHole: false);

        // Legs
        float stride = MathF.Sin((float)(phaseSec * 2.2)) * 22f;
        DrawCapsule(dstC, depthPtr, cx - 22f, cy + 75f, cx - 32f - stride, cy + 195f, 19f, (ushort)(torsoMm + 50), 0xFF4C6EF5u, addShadowHole: false);
        DrawCapsule(dstC, depthPtr, cx + 22f, cy + 75f, cx + 32f + stride, cy + 195f, 19f, (ushort)(torsoMm - 50), 0xFF4C6EF5u, addShadowHole: false);

        // Near-range floating calibration sphere (moves between 0.70 m and 1.35 m to exercise Turbo warm end)
        float orbX = _width * 0.5f + MathF.Cos((float)(phaseSec * 1.85)) * 210f;
        float orbY = 145f + MathF.Sin((float)(phaseSec * 2.4)) * 55f;
        ushort orbMm = (ushort)(980 + (int)(MathF.Sin((float)(phaseSec * 1.7)) * 290f));
        DrawSphere(dstC, depthPtr, orbX, orbY, 30f, orbMm, 0xFFFF6B81u, addShadowHole: true);

        // Populate exact 20-joint Kononect skeleton matching the animated avatar
        PopulateSkeleton(skelPtr, cx, cy, swayZ, lHandX, lHandY, rHandX, rHandY, stride);

        long tsUs = Stopwatch.GetTimestamp() * 1_000_000L / Stopwatch.Frequency;
        return _channel.PublishWriteSlot(slot, tsUs, reportedFps, skeletonActive: true, dCol: 0);
    }

    private void DrawSphere(uint* dstC, ushort* dstD, float cx, float cy, float radius, ushort centerMm, uint colorBgra, bool addShadowHole)
    {
        int x0 = Math.Max(0, (int)(cx - radius - (addShadowHole ? 12 : 1)));
        int x1 = Math.Min(_width - 1, (int)(cx + radius + 1));
        int y0 = Math.Max(0, (int)(cy - radius - 1));
        int y1 = Math.Min(_height - 1, (int)(cy + radius + 1));
        float r2 = radius * radius;
        float invR = 1f / Math.Max(radius, 1f);

        for (int y = y0; y <= y1; y++)
        {
            float dy = y - cy;
            float dy2 = dy * dy;
            int row = y * _width;
            for (int x = x0; x <= x1; x++)
            {
                float dx = x - cx;
                float d2 = dx * dx + dy2;
                if (d2 <= r2)
                {
                    float nz = MathF.Sqrt(MathF.Max(0f, 1f - d2 / r2));
                    ushort dMm = (ushort)Math.Max(300, centerMm - (int)(nz * radius * 4.5f));
                    int idx = row + x;
                    if (dMm < dstD[idx] || dstD[idx] == 0)
                    {
                        dstD[idx] = dMm;
                        // Lambert shading for pleasant RGB look
                        float shade = 0.45f + 0.55f * Math.Clamp(nz * 0.85f - dx * invR * 0.25f - dy * invR * 0.25f, 0f, 1f);
                        uint b = (uint)((colorBgra & 0xFF) * shade);
                        uint g = (uint)(((colorBgra >> 8) & 0xFF) * shade);
                        uint r = (uint)(((colorBgra >> 16) & 0xFF) * shade);
                        dstC[idx] = b | (g << 8) | (r << 16) | 0xFF000000u;
                    }
                }
                else if (addShadowHole && dx < 0 && dx > -radius - 10f)
                {
                    // Simulate realistic Kinect structured-light IR shadow occlusion (depth == 0 mm)
                    float shadowDx = dx + 8f;
                    if (shadowDx * shadowDx + dy2 <= r2 * 0.92f)
                    {
                        dstD[row + x] = 0;
                    }
                }
            }
        }
    }

    private void DrawCapsule(uint* dstC, ushort* dstD, float ax, float ay, float bx, float by, float radius, ushort centerMm, uint colorBgra, bool addShadowHole)
    {
        float minX = MathF.Min(ax, bx) - radius - (addShadowHole ? 10f : 1f);
        float maxX = MathF.Max(ax, bx) + radius + 1f;
        float minY = MathF.Min(ay, by) - radius - 1f;
        float maxY = MathF.Max(ay, by) + radius + 1f;
        int x0 = Math.Max(0, (int)minX);
        int x1 = Math.Min(_width - 1, (int)maxX);
        int y0 = Math.Max(0, (int)minY);
        int y1 = Math.Min(_height - 1, (int)maxY);

        float vx = bx - ax;
        float vy = by - ay;
        float vv = MathF.Max(vx * vx + vy * vy, 1e-4f);
        float r2 = radius * radius;

        for (int y = y0; y <= y1; y++)
        {
            int row = y * _width;
            for (int x = x0; x <= x1; x++)
            {
                float px = x - ax;
                float py = y - ay;
                float h = Math.Clamp((px * vx + py * vy) / vv, 0f, 1f);
                float dx = px - vx * h;
                float dy = py - vy * h;
                float d2 = dx * dx + dy * dy;
                if (d2 <= r2)
                {
                    float nz = MathF.Sqrt(MathF.Max(0f, 1f - d2 / r2));
                    ushort dMm = (ushort)Math.Max(300, centerMm - (int)(nz * radius * 3.2f));
                    int idx = row + x;
                    if (dMm < dstD[idx] || dstD[idx] == 0)
                    {
                        dstD[idx] = dMm;
                        float shade = 0.50f + 0.50f * nz;
                        uint b = (uint)((colorBgra & 0xFF) * shade);
                        uint g = (uint)(((colorBgra >> 8) & 0xFF) * shade);
                        uint r = (uint)(((colorBgra >> 16) & 0xFF) * shade);
                        dstC[idx] = b | (g << 8) | (r << 16) | 0xFF000000u;
                    }
                }
                else if (addShadowHole && dx < 0 && dx > -radius - 9f)
                {
                    float sdx = dx + 7f;
                    if (sdx * sdx + dy * dy <= r2 * 0.85f)
                    {
                        dstD[row + x] = 0;
                    }
                }
            }
        }
    }

    private void PopulateSkeleton(
        KononectSkeletonJoint* j,
        float cx, float cy, float torsoZ,
        float lHandX, float lHandY,
        float rHandX, float rHandY,
        float stride)
    {
        for (int i = 0; i < KononectVideoShmChannel.MaxJoints; i++)
        {
            j[i] = default;
        }

        void SetJoint(int idx, float u, float v, float z, int state = 1)
        {
            float x = (u - 328.9427f) * z / 529.2151f;
            float y = -(v - 236.0f) * z / 525.5639f;
            j[idx] = new KononectSkeletonJoint { X = x, Y = y, Z = z, U = u, V = v, State = state };
        }

        // Standard Kononect 20-joint indexing (0=head/nose, 5/6=shoulders, 7/8=elbows, 9/10=wrists, 11/12=hips, 13/14=knees, 15/16=ankles, 17=neck, 18=pelvis, 19=spine)
        SetJoint(0, cx, cy - 95f, torsoZ - 0.08f);
        SetJoint(17, cx, cy - 55f, torsoZ - 0.02f);
        SetJoint(19, cx, cy + 5f, torsoZ);
        SetJoint(18, cx, cy + 72f, torsoZ + 0.02f);

        SetJoint(5, cx - 42f, cy - 42f, torsoZ - 0.04f);
        SetJoint(7, (cx - 42f + lHandX) * 0.5f, (cy - 42f + lHandY) * 0.5f, torsoZ - 0.12f);
        SetJoint(9, lHandX, lHandY, torsoZ - 0.18f);

        SetJoint(6, cx + 42f, cy - 42f, torsoZ - 0.04f);
        SetJoint(8, (cx + 42f + rHandX) * 0.5f, (cy - 42f + rHandY) * 0.5f, torsoZ - 0.10f);
        SetJoint(10, rHandX, rHandY, torsoZ - 0.14f);

        SetJoint(11, cx - 22f, cy + 75f, torsoZ + 0.03f);
        SetJoint(13, cx - 27f - stride * 0.5f, cy + 135f, torsoZ + 0.05f);
        SetJoint(15, cx - 32f - stride, cy + 195f, torsoZ + 0.05f);

        SetJoint(12, cx + 22f, cy + 75f, torsoZ - 0.01f);
        SetJoint(14, cx + 27f + stride * 0.5f, cy + 135f, torsoZ - 0.03f);
        SetJoint(16, cx + 32f + stride, cy + 195f, torsoZ - 0.05f);
    }

    private void ProducerLoop()
    {
        var sw = Stopwatch.StartNew();
        long frameCounter = 0;
        double fpsWindowStart = sw.Elapsed.TotalSeconds;
        long fpsWindowFrames = 0;

        while (_running)
        {
            double now = sw.Elapsed.TotalSeconds;
            double period = 1.0 / Math.Max(1, _targetHz);

            WriteSingleFrame(now, (float)_measuredFps);
            frameCounter++;
            fpsWindowFrames++;

            double elapsedWin = now - fpsWindowStart;
            if (elapsedWin >= 0.5)
            {
                Volatile.Write(ref _measuredFps, fpsWindowFrames / elapsedWin);
                fpsWindowStart = now;
                fpsWindowFrames = 0;
            }

            double targetNext = now + period;
            double remMs = (targetNext - sw.Elapsed.TotalSeconds) * 1000.0;
            if (remMs > 2.0)
            {
                Thread.Sleep((int)(remMs - 1.0));
            }
            while (_running && sw.Elapsed.TotalSeconds < targetNext)
            {
                Thread.SpinWait(32);
            }
        }
    }

    public void Dispose()
    {
        Stop();
    }
}
