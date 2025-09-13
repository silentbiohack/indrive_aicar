# Data Sources and Licensing Information

## Overview

This document outlines the data sources, licensing terms, and usage rights for the AiCAR project. All data usage complies with the respective licenses and terms of service.

---

## Primary Data Sources

### 1. Roboflow Universe Datasets

#### Dataset 1: Rust and Scratch Detection
- **Source**: https://universe.roboflow.com/seva-at1qy/rust-and-scrach
- **Owner**: seva-at1qy
- **License**: Public Domain (as indicated on Roboflow Universe)
- **Usage**: Detection of car surface damage and rust
- **Label Mapping**: 
  - `rust` → `integrity: damaged`
  - `scratch` → `integrity: damaged`
  - `normal` → `integrity: intact`

#### Dataset 2: Car Scratch and Dent Detection
- **Source**: https://universe.roboflow.com/carpro/car-scratch-and-dent
- **Owner**: carpro
- **License**: CC BY 4.0 (Creative Commons Attribution 4.0)
- **Usage**: Detection of car scratches and dents
- **Label Mapping**:
  - `scratch` → `integrity: damaged`
  - `dent` → `integrity: damaged`
  - `normal` → `integrity: intact`

#### Dataset 3: Car Scratch Detection
- **Source**: https://universe.roboflow.com/project-kmnth/car-scratch-xgxzs
- **Owner**: project-kmnth
- **License**: MIT License
- **Usage**: Additional scratch detection data
- **Label Mapping**:
  - `scratch` → `integrity: damaged`
  - `no-scratch` → `integrity: intact`

### 2. Synthetic and Augmented Data

- **Generated Data**: Augmented versions of original datasets using standard computer vision techniques
- **License**: Inherits license from source datasets
- **Techniques Used**:
  - Geometric transformations (rotation, scaling, cropping)
  - Color space modifications (brightness, contrast, saturation)
  - Noise injection (Gaussian noise, blur)
  - Weather simulation (rain, fog effects)

---

## License Compliance

### Creative Commons Attribution 4.0 (CC BY 4.0)

**Requirements:**
- ✅ **Attribution**: Proper credit given to original dataset creators
- ✅ **Share Alike**: Derivatives can be distributed under different licenses
- ✅ **Commercial Use**: Permitted for commercial applications
- ✅ **Modification**: Allowed with proper attribution

**Attribution Format:**
```
Car Scratch and Dent Dataset by carpro (https://universe.roboflow.com/carpro/car-scratch-and-dent) 
licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
```

### MIT License

**Requirements:**
- ✅ **Attribution**: Copyright notice and license text included
- ✅ **Commercial Use**: Permitted
- ✅ **Modification**: Allowed
- ✅ **Distribution**: Permitted

**Attribution Format:**
```
Car Scratch Detection Dataset by project-kmnth (https://universe.roboflow.com/project-kmnth/car-scratch-xgxzs)
licensed under MIT License
```

### Public Domain

**Requirements:**
- ✅ **No Restrictions**: Can be used for any purpose
- ✅ **No Attribution Required**: Though attribution is provided as best practice

---

## Data Processing and Privacy

### Privacy Protection Measures

1. **License Plate Blurring**:
   - Automatic detection and blurring of license plates
   - Uses OpenCV and EasyOCR for detection
   - Applied to all images before training and inference

2. **Face Blurring**:
   - Automatic detection and blurring of faces in images
   - Uses face_recognition library
   - Protects privacy of individuals in vehicle photos

3. **EXIF Data Removal**:
   - Automatic removal of metadata from images
   - Prevents location tracking and device identification
   - Applied during preprocessing pipeline

### Data Retention Policy

- **Training Data**: Stored locally, not transmitted to external services
- **User Uploads**: Processed locally, deleted after inference
- **Model Outputs**: Only predictions stored, not original images
- **Logs**: Contain no personally identifiable information

---

## Third-Party Libraries and Dependencies

### Core ML Libraries

#### PyTorch
- **License**: BSD 3-Clause License
- **Usage**: Deep learning framework
- **Commercial Use**: ✅ Permitted

#### torchvision
- **License**: BSD 3-Clause License
- **Usage**: Computer vision utilities and pre-trained models
- **Commercial Use**: ✅ Permitted

#### timm (PyTorch Image Models)
- **License**: Apache License 2.0
- **Usage**: Pre-trained model architectures
- **Commercial Use**: ✅ Permitted

### Data Processing Libraries

#### OpenCV
- **License**: Apache License 2.0
- **Usage**: Image processing and computer vision
- **Commercial Use**: ✅ Permitted

#### Pillow (PIL)
- **License**: HPND License (Historical Permission Notice and Disclaimer)
- **Usage**: Image manipulation
- **Commercial Use**: ✅ Permitted

#### NumPy
- **License**: BSD 3-Clause License
- **Usage**: Numerical computing
- **Commercial Use**: ✅ Permitted

### Privacy Libraries

#### face_recognition
- **License**: MIT License
- **Usage**: Face detection for privacy protection
- **Commercial Use**: ✅ Permitted

#### EasyOCR
- **License**: Apache License 2.0
- **Usage**: License plate text detection
- **Commercial Use**: ✅ Permitted

### Web Interface Libraries

#### Streamlit
- **License**: Apache License 2.0
- **Usage**: Web application framework
- **Commercial Use**: ✅ Permitted

---

## Model Weights and Artifacts

### Pre-trained Models

#### ImageNet Pre-trained Weights
- **Source**: torchvision.models
- **License**: BSD 3-Clause (torchvision license)
- **Usage**: Transfer learning base models
- **Commercial Use**: ✅ Permitted

#### Custom Trained Models
- **License**: MIT License (same as project)
- **Usage**: Car state classification
- **Distribution**: Included in project artifacts

---

## Usage Rights and Restrictions

### Permitted Uses

✅ **Commercial Applications**: All components licensed for commercial use
✅ **Modification**: Code and models can be modified
✅ **Distribution**: Can be distributed with proper attribution
✅ **Private Use**: Can be used internally within organizations
✅ **Research**: Academic and research use permitted

### Restrictions and Obligations

⚠️ **Attribution Required**: Must provide proper attribution for CC BY 4.0 and MIT licensed components
⚠️ **License Inclusion**: Must include original license texts
⚠️ **Privacy Compliance**: Must comply with GDPR and local privacy laws
⚠️ **Ethical Use**: Should not be used for discriminatory purposes

### Prohibited Uses

❌ **Surveillance**: Should not be used for unauthorized surveillance
❌ **Discrimination**: Should not be used to discriminate against individuals
❌ **Privacy Violation**: Should not be used to violate privacy rights
❌ **Illegal Activities**: Should not be used for illegal purposes

---

## Compliance Checklist

### Legal Compliance

- [ ] **GDPR Compliance**: Privacy protection measures implemented
- [ ] **Data Minimization**: Only necessary data collected and processed
- [ ] **Right to Erasure**: Ability to delete user data
- [ ] **Consent Management**: Proper consent mechanisms for data processing
- [ ] **Data Protection Impact Assessment**: Conducted for high-risk processing

### Technical Compliance

- [ ] **License Attribution**: All required attributions included
- [ ] **License Files**: Original license texts included in distribution
- [ ] **Privacy Protection**: Automatic PII blurring implemented
- [ ] **Data Security**: Secure data handling and storage
- [ ] **Audit Trail**: Logging of data processing activities

### Ethical Compliance

- [ ] **Bias Testing**: Regular testing for algorithmic bias
- [ ] **Fairness Assessment**: Evaluation across different demographics
- [ ] **Transparency**: Clear documentation of model limitations
- [ ] **Human Oversight**: Human review for critical decisions
- [ ] **Stakeholder Engagement**: Regular feedback from affected communities

---

## Contact Information

### Data Protection Officer
- **Email**: dpo@indrive.com
- **Role**: Privacy compliance and data protection

### Legal Team
- **Email**: legal@indrive.com
- **Role**: License compliance and legal matters

### Technical Team
- **Email**: ml-team@indrive.com
- **Role**: Technical implementation and model development

---

## Updates and Revisions

### Version History

- **v1.0** (2024-01-XX): Initial version
- **v1.1** (TBD): Updates based on legal review
- **v2.0** (TBD): Updates for production deployment

### Review Schedule

- **Quarterly Review**: Legal and compliance review every 3 months
- **Annual Audit**: Comprehensive audit of all data sources and licenses
- **Ad-hoc Updates**: Updates as needed for new data sources or legal changes

---

## Disclaimer

This document provides information about data sources and licensing to the best of our knowledge at the time of writing. Users are responsible for:

1. Verifying current license terms for all data sources
2. Ensuring compliance with applicable laws and regulations
3. Obtaining necessary permissions for their specific use case
4. Consulting with legal counsel for commercial deployments

The information in this document does not constitute legal advice and should not be relied upon as such.

---

## Appendix: License Texts

### MIT License

```
MIT License

Copyright (c) 2024 AiCAR Project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Creative Commons Attribution 4.0 International

```
Creative Commons Attribution 4.0 International Public License

By exercising the Licensed Rights (defined below), You accept and agree to be bound by the terms and conditions of this Creative Commons Attribution 4.0 International Public License ("Public License"). To the extent this Public License may be interpreted as a contract, You are granted the Licensed Rights in consideration of Your acceptance of these terms and conditions, and the Licensor grants You such rights in consideration of benefits the Licensor receives from making the Licensed Material available under these terms and conditions.

[Full license text available at: https://creativecommons.org/licenses/by/4.0/legalcode]
```

### Apache License 2.0

```
Apache License
Version 2.0, January 2004
http://www.apache.org/licenses/

[Full license text available at: http://www.apache.org/licenses/LICENSE-2.0]
```