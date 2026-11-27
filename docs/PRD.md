# PRD ADDENDUM – CROSS-PLATFORM DEVELOPMENT AND DEPLOYMENT

**Product:** DualCam AI – Facial Expression Analytics  
**Specification version:** 1.1  
**Platform strategy:** Windows development + Ubuntu Jetson production  
**Source control:** GitHub  
**Development IDE:** Antigravity

## 1. UPDATED PRODUCT REQUIREMENT

The application must support two operating environments:

1. Windows 10/11 – development, testing, debugging and simulation.
2. Ubuntu Linux on NVIDIA Jetson Orin Nano Super – hardware-integrated production deployment.

The same application source code and core business logic must operate on both environments.

The application must automatically identify its execution environment and load the appropriate hardware, video capture, inference and deployment configuration.

Do not create two independent applications.

Maintain one codebase with platform-specific adapters.

## 2. DEVELOPMENT AND DEPLOYMENT WORKFLOW

### Stage A – Windows development

Development will happen on the Windows laptop using Antigravity.

Responsibilities:
- Build Python backend.
- Build React frontend.
- Implement camera management.
- Develop face detection.
- Develop face tracking.
- Develop facial expression classification.
- Develop aggregation logic.
- Implement APIs and WebSocket communication.
- Build dashboard.
- Write unit and integration tests.
- Test using available USB webcams or recorded test footage.
- Commit and push code to GitHub.

Windows must support a development mode that does not require Jetson hardware.

### Stage B – GitHub

GitHub will be the central source code repository.

The repository must contain:
- Backend source code.
- Frontend source code.
- Model configuration and model-loading code.
- Installation scripts.
- Deployment scripts.
- Tests.
- Documentation.
- Configuration templates.
- Dependency manifests.

The repository must NOT contain:
- Python virtual environments.
- node_modules.
- Large generated TensorRT engine files.
- Local database files.
- Temporary video recordings.
- Secrets or API keys.
- Unlicensed model weights or datasets.

### Stage C – Ubuntu Jetson deployment

On the Jetson:
1. Install compatible Ubuntu and JetPack environment.
2. Clone GitHub repository.
3. Create Linux Python environment.
4. Install Linux-compatible backend dependencies.
5. Configure camera device paths.
6. Configure inference backend (TensorRT / CUDA).
7. Build frontend.
8. Start backend and frontend.
9. Configure automatic startup via systemd.
