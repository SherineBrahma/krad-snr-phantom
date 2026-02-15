# SNR in Radial Multi-Coil MRI
This repository provides a method for estimating SNR directly from k-space data in radial multi-coil MRI. Unlike conventional image-domain methods, it is independent of reconstruction algorithms and unaffected by inhomogeneous noise distribution across the MRI image due to multicoil reconstruction. It is less sensitive to undersampling factors, providing more reliable SNR estimation, which is useful for tasks such as generating realistic noise levels in simulated k-space datasets and evaluating pulse sequences, RF coils, and MR systems across different field strengths. A brief overview is provided in the video below.

https://github.com/user-attachments/assets/829885ef-0619-4d6d-bbd7-74af3e20fd57

<a id="publication"></a>
| [arXiv](blank) | [citation](#bibtex-citation) |

Note: The paper is under internal review before journal submission and will be updated soon. However, the derivation can also be found in [link](https://depositonce.tu-berlin.de/items/48d2ff18-3ddc-440a-9088-ec86d3f9dc42).

**Contribution**: Sherine Brahma, Christoph Kolbitsch, and Tobias Schaeffter.

# Installation

### 1. Use YAML File
This repository is under construction. Use the YAML file named "packages.yaml" to manually install the required packages in your environment.

# Citation

<a id="bibtex-citation"></a>

If you found our work useful, please consider citing it. The BibTeX is provided below:

```bibtex
@article{brahma2024krad,
  title={Determining Signal-to-Noise Ratio in k-space for radial MRI using multichannel receive coils},
  author={Brahma, Sherine and Kolbitsch, Christoph and Schaeffter, Tobias},
  journal={arXiv preprint},
  year={2025}
}
```
