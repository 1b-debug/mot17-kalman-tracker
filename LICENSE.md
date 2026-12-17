# Rights and provenance · 许可与来源

The repository owner 1b-debug retains rights in original material to the extent applicable. This notice grants no additional license beyond GitHub's terms and applicable law. Third-party projects, model files, benchmark annotations and recordings remain under their respective terms. The repository contains no MOT17 source recordings or redistributed detector weights.

本项目原有及新增材料在适用范围内由 1b-debug 保留权利。公开展示遵循 GitHub 服务条款，其他用途请另行获得授权。第三方代码、权重、标注和录像各有其许可。复现实验时从来源方获取数据。

- [MOTChallenge MOT17](https://motchallenge.net/data/MOT17/), Milan et al., MOT16: A Benchmark for Multi-Object Tracking (2016). Use the FRCNN public detections supplied with MOT17. This study distributes aggregate counts and selected ID transitions.
- [TrackEval](https://github.com/JonathonLuiten/TrackEval), Luiten et al., HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking, IJCV 2021. Version 1.3.0 supplies MOTChallenge preprocessing, HOTA, Identity and CLEAR evaluation.
- [SciPy](https://scipy.org/), BSD-3-Clause. The new study uses its rectangular assignment solver, tested against this repository's Hungarian implementation.
- [NumPy](https://numpy.org/), BSD-3-Clause. [OpenCV](https://github.com/opencv/opencv), Apache-2.0. [ImageIO-FFmpeg](https://github.com/imageio/imageio-ffmpeg), BSD-2-Clause wrapper. External binaries have their own licenses.
- Historical video comparisons involve [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO11 and [BYTE](https://arxiv.org/abs/2110.06864). Their weights and third-party code are outside this notice.
