# Related work for the appendix

All 21 papers below were checked against the paper itself (arXiv abstract, full text for the key ones, and venue or Crossref records) on 2026-12-01. BibTeX keys match `refs.bib`.

**The framing to keep in mind:** Nakkiran et al. define effective model complexity (EMC) relative to the whole training procedure. Their own Sec. 5 says data augmentation moves the interpolation threshold to the right. So if tuning the learning rate *moves* the peak, their framework predicts that. Our hypothesis is only supported if tuning makes the peak *smaller* while the tuned model still fits the noisy labels.

## Group 1: The training recipe can create, enlarge or remove the peak; the best learning rate depends on width

| Key | Paper | What it shows | How it bears on us |
|---|---|---|---|
| liu2023understanding | Liu and Flanigan, OPT 2023 workshop | The model-wise peak appears only if the optimizer reaches a low enough loss. A smaller or decaying learning rate removes the peak at a fixed budget, and training about 10 times longer brings it back. Random features and two-layer nets. | The most direct support for "the recipe controls the peak." It also matches the toy: a smaller learning rate delays fitting. |
| nakkiran2021optimal | Nakkiran, Venkat, Kakade, Ma, ICLR 2021 | Weight decay tuned per model size makes test error largely monotonic for random features and 5-layer CNNs on CIFAR-100. "No single regularization value is optimal for all models." | The closest precedent: per-size tuning (of weight decay rather than learning rate) removes the peak. Same first author as the target paper. |
| heckel2021early | Heckel and Yilmaz, ICLR 2021 | Epoch-wise double descent comes from layers learning at different speeds. Scaling step sizes per layer removes it, including for ResNet-18 on CIFAR-10 with label noise. | Step size alone creates or removes the epoch-wise peak. Epoch-wise only. |
| yang2021tensor | Yang et al., NeurIPS 2021 (Tensor Programs V, muP) | Under standard parametrization, the best learning rate shifts with width. In SP, wider is not always better. | Supports the premise that one learning rate cannot suit every width. Does not study double descent. |
| yilmaz2022regularization | Yilmaz and Heckel, ISIT 2022 | Double descent in the regularization strength. Tuning each layer's regularization removes it (CNN and ResNet-18 on CIFAR-10 with noise). | How hyperparameters are set decides whether a peak appears. |
| kuzborskij2021role | Kuzborskij et al., NeurIPS 2021 | In least squares, double descent is explained by optimization quantities (the smallest nonzero eigenvalue). | Theory tying the peak to optimization. |
| curth2023uturn | Curth, Jeffares, van der Schaar, NeurIPS 2023 | In non-deep models, the second descent depends on how complexity is counted, and the peak can be moved or removed. | An analogy only (no deep nets). |

## Group 2: Explaining our results (memorization timing, learning rate as early stopping, epoch-wise mechanisms)

| Key | Paper | What it shows | How it bears on us |
|---|---|---|---|
| arpit2017closer | Arpit et al., ICML 2017 | Networks learn simple patterns before memorizing noise. | Why test error is lowest early and rises as noisy labels are memorized. |
| zhang2017understanding | Zhang et al., ICLR 2017 | Standard networks can fit random labels. | Wide networks eventually interpolate label noise. |
| liu2020early | Liu et al., NeurIPS 2020 | With noisy labels, networks fit the correct labels first, then memorize the wrong ones. | The clearest citation for the early-learning-then-memorization curves. |
| li2020gradient | Li, Soltanolkotabi, Oymak, AISTATS 2020 | Early gradient descent fits the correct labels; fitting noise needs the weights to move far from initialization. | Basis for "a smaller learning rate at a fixed budget acts like early stopping." |
| ali2019continuous | Ali, Kolter, Tibshirani, AISTATS 2019 | Gradient-flow risk at time t is within 1.69 times the ridge risk at lambda = 1/t. | Training time works like ridge, linking the learning-rate effect to nakkiran2021optimal. |
| li2019towards | Li, Wei, Ma, NeurIPS 2019 | A large initial learning rate regularizes. A small learning rate memorizes some patterns faster. | Caution: in their SGD setting the small learning rate memorizes *faster*, the opposite of our Adam toy. Cite only for "learning rate is implicit regularization." |
| stephenson2021when | Stephenson and Lee, 2021 preprint | Epoch-wise double descent needs a critical noise level plus slow but informative features. | When early stopping beats long training under noise. Preprint only. |
| pezeshki2022multiscale | Pezeshki et al., ICML 2022 | Epoch-wise double descent comes from features learned at different speeds. | The step size sets those speeds. |

## Group 3: Support for the paper's view (the peak is tied to interpolation)

| Key | Paper | What it shows |
|---|---|---|
| nakkiran2020deep | Nakkiran et al., ICLR 2020 (target) | The peak holds across SGD and Adam, schedules and augmentation. Model-wise double descent survives optimal early stopping in some settings (Fig. 19, CIFAR-100). |
| belkin2019reconciling | Belkin et al., PNAS 2019 | The original double descent curve: the peak sits at the interpolation threshold. |
| advani2020high | Advani, Saxe, Sompolinsky, Neural Networks 2020 | Overtraining is worst when parameters about match samples. Also ties the peak to training time. |
| mei2022generalization | Mei and Montanari, CPAM 2022 | Exact asymptotics for random features show the peak near interpolation. |
| hastie2022surprises | Hastie et al., Ann. Stat. 2022 | Minimum-norm (ridgeless) interpolation reproduces double descent. |
| spigler2019jamming | Spigler et al., J. Phys. A 2019 | The test error peaks in a cusp at the transition where the net becomes able to fit the data. This predicts the peak follows the fitting threshold wherever tuning puts it. |
| geiger2020scaling | Geiger et al., J. Stat. Mech. 2020 | The output norm diverges at the jamming threshold, explaining the peak there. |
| quetu2023dodging | Quetu and Tartaglione, ICIP 2023 | L2 regularization fades the peak on MNIST but not for ResNet-18 on CIFAR. Lambda was fixed, not tuned per size. |

## Strongest each way

- **For us:**
  - liu2023understanding;
  - nakkiran2021optimal;
  - heckel2021early;
  - yang2021tensor, for the premise only.
- **Against us:**
  - nakkiran2020deep, because EMC absorbs a moved peak;
  - spigler2019jamming, because the peak follows the fitting transition.

## Do not cite

- Dubost et al., arXiv:2106.02100 ("Double Descent Optimization Pattern and Aliasing"): only the abstract could be checked, and it is a preprint.
- Mei and Montanari, or Hastie et al., as saying that optimal ridge removes the peak: not verified in their text.
