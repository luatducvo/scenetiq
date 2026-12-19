from typing import Any

import numpy as np
import numpy.typing as npt

from scenetiq.infrastructure.models.gpu_memory import free_gpu_memory


class GeoCalibUpEstimator:
    def estimate(
        self, images: npt.NDArray[np.uint8], focals: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        try:
            return self._estimate(images, focals)
        finally:
            free_gpu_memory()

    def _estimate(self, images: Any, focals: Any) -> npt.NDArray[np.float32]:
        import torch
        from geocalib import GeoCalib

        model = GeoCalib().to("cuda")
        ups: list[np.ndarray] = []
        for i, image in enumerate(images):
            tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
            priors = {"focal": torch.tensor(float(focals[i]), device="cuda")}
            result = model.calibrate(tensor.to("cuda"), priors=priors)
            ups.append(result["gravity"].vec3d.reshape(3).cpu().numpy())
        return np.stack(ups).astype(np.float32)
