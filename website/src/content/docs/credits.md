---
title: "Credits, Citations & Open-Source Acknowledgments"
description: "Research papers, algorithms, hardware reverse-engineering communities, and open-source repositories that Kononect builds upon."
---

Kononect stands on the shoulders of extraordinary open-source hardware engineering, computer vision, inverse kinematics, and real-time systems research. We gratefully acknowledge and credit the papers, authors, and open-source projects whose ideas, models, and foundations Kononect builds upon:

## Pose Estimation, Segmentation & 3D Human Motion Research

- **ViTPose & ViTPose++** — Yufei Xu, Jing Zhang, Qiming Zhang, and Dacheng Tao, *"ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation"* (NeurIPS 2022) & *"ViTPose++: Vision Transformer Foundation Model for Generic Body Pose Estimation"* (IEEE TPAMI 2023) — [`ViTAE-Transformer/ViTPose`](https://github.com/ViTAE-Transformer/ViTPose) / [`open-mmlab/mmpose`](https://github.com/open-mmlab/mmpose).
- **DARK Pose** — Feng Zhang, Xiatian Zhu, Hanbin Dai, Mao Ye, and Ce Zhu, *"Distribution-Aware Coordinate Representation for Human Pose Estimation"* (CVPR 2020) — sub-pixel Taylor-series Gaussian peak decoding implemented in Kononect's fused GPU kernels.
- **Ultralytics YOLO11-Seg** — Glenn Jocher and Jing Qiu, [`ultralytics/ultralytics`](https://github.com/ultralytics/ultralytics) — real-time person & foreground occluder segmentation (`yolo11n-seg`, `yolo11s-seg`) offloaded asynchronously to secondary iGPU.
- **RTMW / RTMW3D & SimCC** — Tao Jiang et al., *"RTMW: Real-Time Multi-Person 2D and 3D Whole-body Pose Estimation"* (ACM MM 2024, [`open-mmlab/mmpose`](https://github.com/open-mmlab/mmpose)) — whole-body landmark design and SimCC coordinate benchmark reference.
- **WHAM** — Soyong Shin, Juyong Kim, Eni Halilaj, and Michael J. Black, *"WHAM: Reconstructing World-grounded Humans with Accurate 3D Motion"* (CVPR 2024, [`yohanshin/WHAM`](https://github.com/yohanshin/WHAM)) — world-grounded contact & occlusion motion priors.
- **GVHMR** — Zehong Shen, Huaijin Pi, Yan Xia, Zhi Cen, Sida Peng, Zechen Hu, Hujun Bao, Ruizhen Hu, and Xiaowei Zhou, *"World-Grounded Human Motion Recovery via Gravity-View Coordinates"* (SIGGRAPH Asia 2024, [`zju3dv/GVHMR`](https://github.com/zju3dv/GVHMR)) — gravity-view frame inspiring Kononect's crouch/bend coordinate frame.
- **SKEL** — Marilyn Keller, Keenon Werling, Soyong Shin, Scott Delp, Sergi Pujades, C. Karen Liu, and Michael J. Black, *"From Skin to Skeleton: Towards Biomechanically Accurate 3D Digital Humans"* (SIGGRAPH Asia 2023, [`MarilynKeller/SKEL`](https://github.com/MarilynKeller/SKEL)) — anatomical range-of-motion and skeletal priors.
- **HybrIK** — Jiefeng Li, Chao Xu, Zhicun Chen, Siyuan Bian, Lixin Yang, and Cewu Lu, *"HybrIK: A Hybrid Analytical-Neural Inverse Kinematics Solution for 3D Human Pose and Shape Estimation"* (CVPR 2021, [`Jeff-sjtu/HybrIK`](https://github.com/Jeff-sjtu/HybrIK)) — hybrid neural-analytical limb IK paradigm.

## SOTA Inverse Kinematics, Signal Filtering & Multi-View Optimization

- **FABRIK** — Andreas Aristidou and Joan Lasenby, *"FABRIK: A fast, iterative solver for the Inverse Kinematics problem"* (Graphical Models, 2011) — extended with 3D swing cones, 1-DOF anatomical hinges, and floor grounding in `kononect/ik_solver.py`.
- **Analytical Swivel-Angle 2-Bone IK** — Marcelo Kallmann, *"Analytical Inverse Kinematics with Body Posture Control"* (Journal of Graphics Tools, 2008) — closed-form Law-of-Cosines limb IK with temporal swivel continuity for occluded knees and elbows in `kononect/ik_solver.py`.
- **Damped Least-Squares (DLS) Null-Space IK** — Charles W. Wampler (IEEE Trans. SMC, 1986) & Samuel R. Buss, *"Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least Squares methods"* (2004) — singularity-free null-space posture regularization in `kononect/ik_solver.py`.
- **1€ Filter (One-Euro Filter)** — Géry Casiez, Nicolas Roussel, and Daniel Vogel, *"1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems"* (ACM CHI 2012) — extended into Kononect's decoupled anisotropic XY/Z `OneEuroAniso` filter.
- **Hungarian Assignment, Huber M-Estimation & RANSAC** — H. W. Kuhn (1955) / J. Munkres (1957), P. J. Huber (1964), and M. A. Fischler & R. C. Bolles (CACM 1981) — multi-peak bilateral L/R disambiguation, multi-view triangulation, bundle adjustment, and 6D Kalman outlier gating.

## Hardware Reverse Engineering, VR Platforms, GPU Compute & UI Frameworks

- **[`phystools/Chrono`](https://github.com/phystools/Chrono)** — GPU roofline optimization methodology, Wave32 ROCm/HIP kernel engineering, and documentation design language.
- **[`OpenKinect/libfreenect`](https://github.com/OpenKinect/libfreenect)** — Foundational Xbox 360 Kinect USB protocol, PrimeSense PS1080 register documentation, and depth-to-RGB calibration community work.
- **[`inspirit/PS3EYEDriver`](https://github.com/inspirit/PS3EYEDriver)** & **Linux `gspca_ov534`** — PlayStation 3 Eye `OV534` / `OV7720` SCCB initialization and `60–187 Hz` sensor register documentation.
- **[`KinectToVR/Amethyst`](https://github.com/KinectToVR/Amethyst)** — Open-source VR full-body tracking platform integrated via [`phystools/kononectplugin`](https://github.com/phystools/kononectplugin).
- **Runtime, Drivers & Desktop UI** — [ONNX Runtime](https://github.com/microsoft/onnxruntime) (TensorRT / CUDA / ROCm / DirectML / OpenVINO / CoreML), [PyTorch](https://github.com/pytorch/pytorch), [Numba](https://github.com/numba/numba), [OpenCV](https://github.com/opencv/opencv), [NumPy](https://github.com/numpy/numpy), [libusb](https://github.com/libusb/libusb) & [Zadig](https://zadig.akeo.ie/), [Avalonia UI](https://github.com/AvaloniaUI/Avalonia) & [SkiaSharp (`SKRuntimeEffect`)](https://github.com/mono/SkiaSharp), [PySide6](https://doc.qt.io/qtforpython-6/) & [PySide6-Fluent-Widgets (`PyQt-Fluent-Widgets`)](https://github.com/zhiyiYo/PyQt-Fluent-Widgets), and [Astro Starlight](https://starlight.astro.build/).
