# [TMM 2026] Unifying Amplitude-Phase Coupling and Endogenous Priors for Low-Light Image Enhancement
The code of Mutual compensation in Amplitude-Phase and Endogenous Prior Mining for Low-Light Image Enhancement

- *Tongshun Zhang, Zixuan Zhong, Pingping Liu, Jin Kuang, Yubing lu, Dong Liu, Qiuzhan Zhou*
- *College of Computer Science and Technology, Jilin University*
- *Key Laboratory of Symbolic Computation and Knowledge Engineering of Ministry of Education*
- *Xiangnan University*
- *College of Communication Engineering, Jilin University*

## 🔥 News
- [10/2026] This paper accepted to TMM.
- [09/2026] The code is released.

## 1. Abstract
Frequency-domain methods have shown strong potential for low-light image enhancement (LLIE) because they can effectively regulate global illumination. However, most existing methods assume that amplitude and phase can be restored independently, while overlooking their inherent spectral coupling. This artificial decoupling often leads to information inconsistency and structural distortions. To address this issue, we propose a frequency-spatial framework that jointly models spectral interaction and reliable prior guidance. We first empirically analyze the coupling between amplitude and phase and develop an Amplitude-Phase Adaptive Compensation Fusion (APACF) module. Instead of enforcing a hard separation between the two components, APACF enables their bidirectional interaction, resulting in spectrally coherent restoration. In addition, directly extracting priors from raw low-light inputs is unreliable, since severe noise and underexposure destroy critical visual content. To alleviate this problem, we introduce an Endogenous Reliability Prior (ERP). Specifically, we treat an intermediate result, preliminarily restored in the frequency domain and already close to the ground-truth illumination, as a high-fidelity source for extracting complementary pseudo-infrared and gradient cues. Based on ERP, we further design a Dual-Modal Guided Refinement Network (DGRN) to inject these purified structural cues into the decoder, thereby recovering missing fine textures more accurately. Extensive experiments on benchmark datasets show that our method achieves state-of-the-art performance and consistently surpasses existing methods in both quantitative metrics and visual quality.

## Overall Architecture

## Performance

## 2. Prepare Dataset

LOL-v1 [Baidu Disk](https://pan.baidu.com/share/init?surl=ZAC9TWR-YeuLIkWs3L7z4g&pwd=cyh2) (code: cyh2), [Google Drive](https://drive.google.com/file/d/1L-kqSQyrmMueBh_ziWoPFhfsAh50h20H/view?usp=sharing). From [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer).

LOL-v2 [Baidu Disk](https://pan.baidu.com/share/init?surl=ZAC9TWR-YeuLIkWs3L7z4g&pwd=cyh2) (code: cyh2), [Google Drive](https://drive.google.com/file/d/1Ou9EljYZW8o5dbDCf9R34FS8Pd8kEp2U/view?usp=sharing). From [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer).

LSRW-Huawei [Baidu Disk](https://pan.baidu.com/s/1XHWQAS0ZNrnCyZ-bq7MKvA) (code:wmrr). From [R2RNet](https://github.com/JianghaiSCU/R2RNet).

## 3. Create Environment

### Installation


### 4. Train
```
python train.py -opt ./options/train/LSRW-Huawei.yml
```

### 5. Test
```
python test.py -opt ./options/test/LSRW-Huawei.yml
```

### 6. Pre-trained Models and Outputs
RGB-TIR [Google Drive](https://drive.google.com/file/d/1Zb79-eGYB_uqthmRZSGwfsfsjdGNVRH2/view?usp=sharing).


## Citation Information


