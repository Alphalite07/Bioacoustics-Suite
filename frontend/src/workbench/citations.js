// Verified references for the Help -> About & Citations modal.
// Keep this list in step with docs/REFERENCES.bib and CITATION.cff.

export const PROJECT_VERSION = 'v1.2'
export const PROJECT_LICENSE = 'MIT'

export const KEY_REFERENCES = [
  {
    id: 'triton',
    text: 'Wiggins, S. M., Roch, M. A., & Hildebrand, J. A. (2010). TRITON software package: Analyzing large passive acoustic monitoring data sets using MATLAB. JASA, 128(4), 2299. doi:10.1121/1.3508074',
  },
  {
    id: 'pamguard',
    text: 'Gillespie, D., & Mellinger, D. (2009). PAMGUARD: Semiautomated, open source software for real-time acoustic detection and localization of cetaceans. JASA, 125(4), 2547. doi:10.1121/1.4808713',
  },
  {
    id: 'raven',
    text: 'K. Lisa Yang Center for Conservation Bioacoustics, Cornell Lab of Ornithology. (2024). Raven Pro: Interactive Sound Analysis Software (Version 1.6.5) [Computer software]. https://ravensoundsoftware.com/',
  },
  {
    id: 'aplose',
    text: 'Keribin, E., Morin, E., & Vovard, R. / Project OSmOSE. (2024). APLOSE: A scalable web-based annotation tool for marine bioacoustics. https://github.com/Project-OSmOSE/APLOSE',
  },
  {
    id: 'praat',
    text: 'Boersma, P., & Weenink, D. Praat: doing phonetics by computer [Computer program]. https://www.praat.org/',
  },
  {
    id: 'parselmouth',
    text: 'Jadoul, Y., Thompson, B., & de Boer, B. (2018). Introducing Parselmouth: A Python interface to Praat. Journal of Phonetics, 71, 1-15. doi:10.1016/j.wocn.2018.07.001',
  },
  {
    id: 'tkeo',
    text: 'Kandia, V., & Stylianou, Y. (2006). Detection of sperm whale clicks based on the Teager-Kaiser energy operator. Applied Acoustics, 67(11-12), 1144-1163. doi:10.1016/j.apacoust.2006.05.007',
  },
  {
    id: 'gpl',
    text: "Helble, T. A., Ierley, G. R., D'Spain, G. L., Roch, M. A., & Hildebrand, J. A. (2012). A generalized power-law detection algorithm for humpback whale vocalizations. JASA, 131(4), 2682-2699.",
  },
  {
    id: 'aci',
    text: 'Pieretti, N., Farina, A., & Morri, D. (2011). A new methodology to infer the singing activity of an avian community: The Acoustic Complexity Index (ACI). Ecological Indicators, 11(3), 868-873. doi:10.1016/j.ecolind.2010.11.005',
  },
  {
    id: 'adi-aei',
    text: 'Villanueva-Rivera, L. J., Pijanowski, B. C., Doucette, J., & Pekin, B. (2011). A primer of acoustic analysis for landscape ecologists. Landscape Ecology, 26, 1233-1246. doi:10.1007/s10980-011-9636-9',
  },
  {
    id: 'watkins',
    text: 'Sayigh, L., Daher, M. A., Allen, J., Gordon, H., Joyce, K., Stuhlmann, C., & Tyack, P. (2016). The Watkins Marine Mammal Sound Database: An online, freely accessible resource. Proceedings of Meetings on Acoustics, 27(1), 040013. doi:10.1121/2.0000358',
  },
  {
    id: 'pytorch',
    text: 'Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 2019.',
  },
]

export const PROJECT_BIBTEX = `@software{bioacoustics_suite_v1_2,
  author  = {{Alphalite07}},
  title   = {Bioacoustics Suite},
  version = {1.2.0},
  year    = {2026},
  url     = {https://github.com/Alphalite07/Bioacoustics-Suite},
  note    = {MIT license. Marine and ultrasonic passive acoustic monitoring workbench.}
}

@article{wiggins2010triton,
  author  = {Wiggins, Sean M. and Roch, Marie A. and Hildebrand, John A.},
  title   = {{TRITON} software package: Analyzing large passive acoustic monitoring data sets using {MATLAB}},
  journal = {The Journal of the Acoustical Society of America},
  volume  = {128},
  number  = {4},
  pages   = {2299},
  year    = {2010},
  doi     = {10.1121/1.3508074}
}

@article{gillespie2009pamguard,
  author  = {Gillespie, Douglas and Mellinger, David},
  title   = {{PAMGUARD}: Semiautomated, open source software for real-time acoustic detection and localization of cetaceans},
  journal = {The Journal of the Acoustical Society of America},
  volume  = {125},
  number  = {4},
  pages   = {2547},
  year    = {2009},
  doi     = {10.1121/1.4808713}
}

@software{ravenpro,
  author = {{K. Lisa Yang Center for Conservation Bioacoustics at the Cornell Lab of Ornithology}},
  title  = {{Raven Pro}: Interactive Sound Analysis Software},
  year   = {2024},
  version = {1.6.5},
  url    = {https://ravensoundsoftware.com/}
}

@software{praat,
  author = {Boersma, Paul and Weenink, David},
  title  = {Praat: doing phonetics by computer},
  note   = {Computer program},
  url    = {https://www.praat.org/}
}

@article{jadoul2018parselmouth,
  author  = {Jadoul, Yannick and Thompson, Bill and de Boer, Bart},
  title   = {Introducing {Parselmouth}: A {Python} interface to {Praat}},
  journal = {Journal of Phonetics},
  volume  = {71},
  pages   = {1--15},
  year    = {2018},
  doi     = {10.1016/j.wocn.2018.07.001}
}

@article{kandia2006tkeo,
  author  = {Kandia, V. and Stylianou, Y.},
  title   = {Detection of sperm whale clicks based on the {Teager--Kaiser} energy operator},
  journal = {Applied Acoustics},
  volume  = {67},
  number  = {11--12},
  pages   = {1144--1163},
  year    = {2006},
  doi     = {10.1016/j.apacoust.2006.05.007}
}

@article{helble2012gpl,
  author  = {Helble, Tyler A. and Ierley, Glenn R. and D'Spain, Gerald L. and Roch, Marie A. and Hildebrand, John A.},
  title   = {A generalized power-law detection algorithm for humpback whale vocalizations},
  journal = {The Journal of the Acoustical Society of America},
  volume  = {131},
  number  = {4},
  pages   = {2682--2699},
  year    = {2012}
}

@article{pieretti2011aci,
  author  = {Pieretti, Nadia and Farina, Almo and Morri, Davide},
  title   = {A new methodology to infer the singing activity of an avian community: The Acoustic Complexity Index ({ACI})},
  journal = {Ecological Indicators},
  volume  = {11},
  number  = {3},
  pages   = {868--873},
  year    = {2011},
  doi     = {10.1016/j.ecolind.2010.11.005}
}

@article{villanuevarivera2011adi,
  author  = {Villanueva-Rivera, Luis J. and Pijanowski, Bryan C. and Doucette, Jarrod and Pekin, Bryan},
  title   = {A primer of acoustic analysis for landscape ecologists},
  journal = {Landscape Ecology},
  volume  = {26},
  pages   = {1233--1246},
  year    = {2011},
  doi     = {10.1007/s10980-011-9636-9}
}

@article{boelman2007bio,
  author  = {Boelman, Natalie T. and Asner, Gregory P. and Hart, Patrick J. and Martin, Roberta E.},
  title   = {Multi-trophic invasion resistance in {Hawaii}: Bioacoustics, field surveys, and airborne remote sensing},
  journal = {Ecological Applications},
  volume  = {17},
  number  = {8},
  pages   = {2137--2144},
  year    = {2007},
  doi     = {10.1890/07-0004.1}
}

@article{kasten2012ndsi,
  author  = {Kasten, Eric P. and Gage, Stuart H. and Fox, Jordan and Joo, Wooyeong},
  title   = {The Remote Environmental Assessment Laboratory's Acoustic Library: An archive for studying soundscape ecology},
  journal = {Ecological Informatics},
  volume  = {12},
  pages   = {50--67},
  year    = {2012},
  doi     = {10.1016/j.ecoinf.2012.08.001}
}

@inproceedings{sayigh2016watkins,
  author    = {Sayigh, Laela and Daher, Mary Ann and Allen, Jason and Gordon, H. and Joyce, K. and Stuhlmann, C. and Tyack, Peter},
  title     = {The {Watkins} Marine Mammal Sound Database: An online, freely accessible resource},
  booktitle = {Proceedings of Meetings on Acoustics},
  volume    = {27},
  number    = {1},
  pages     = {040013},
  year      = {2016},
  doi       = {10.1121/2.0000358}
}

@inproceedings{he2016resnet,
  author    = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  title     = {Deep Residual Learning for Image Recognition},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {770--778},
  year      = {2016}
}

@inproceedings{liu2022convnext,
  author    = {Liu, Zhuang and Mao, Hanzi and Wu, Chao-Yuan and Feichtenhofer, Christoph and Darrell, Trevor and Xie, Saining},
  title     = {A {ConvNet} for the 2020s},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {11976--11986},
  year      = {2022}
}

@inproceedings{paszke2019pytorch,
  author    = {Paszke, Adam and Gross, Sam and Massa, Francisco and Lerer, Adam and Bradbury, James and Chanan, Gregory and Killeen, Trevor and Lin, Zeming and Gimelshein, Natalia and Antiga, Luca and Desmaison, Alban and K{\\"o}pf, Andreas and Yang, Edward and DeVito, Zachary and Raison, Martin and Tejani, Alykhan and Chilamkurthy, Sasank and Steiner, Benoit and Fang, Lu and Bai, Junjie and Chintala, Soumith},
  title     = {{PyTorch}: An Imperative Style, High-Performance Deep Learning Library},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2019}
}

@inproceedings{mcfee2015librosa,
  author    = {McFee, Brian and Raffel, Colin and Liang, Dawen and Ellis, Daniel P. W. and McVicar, Matt and Battenberg, Eric and Nieto, Oriol},
  title     = {{librosa}: Audio and Music Signal Analysis in {Python}},
  booktitle = {Proceedings of the 14th Python in Science Conference (SciPy)},
  pages     = {18--24},
  year      = {2015}
}
`
