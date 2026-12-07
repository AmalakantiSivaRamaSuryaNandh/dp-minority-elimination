import re
from pathlib import Path
p = Path(__file__).resolve().parent.parent / "manuscript" / "references.bib"
bib = p.read_text(encoding="utf-8-sig")
new = {
 "hay2010": "@article{hay2010, author={Hay, M. and Rastogi, V. and Miklau, G. and Suciu, D.}, title={Boosting the accuracy of differentially private histograms through consistency}, journal={Proceedings of the VLDB Endowment}, volume={3}, number={1}, pages={1021--1032}, year={2010}, doi={10.14778/1920841.1920970}}",
 "lee2015": "@inproceedings{lee2015, author={Lee, J. and Wang, Y. and Kifer, D.}, title={Maximum likelihood postprocessing for differential privacy under consistency constraints}, booktitle={Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining}, pages={635--644}, year={2015}}",
 "mckenna2019pgm": "@inproceedings{mckenna2019pgm, author={McKenna, R. and Sheldon, D. and Miklau, G.}, title={Graphical-model based estimation and inference for differential privacy}, booktitle={Proceedings of the 36th International Conference on Machine Learning}, series={Proceedings of Machine Learning Research}, volume={97}, pages={4435--4444}, year={2019}}",
 "zhu2021bias": "@inproceedings{zhu2021bias, author={Zhu, K. and Van Hentenryck, P. and Fioretto, F.}, title={Bias and variance of post-processing in differential privacy}, booktitle={Proceedings of the AAAI Conference on Artificial Intelligence}, volume={35}, number={12}, pages={11177--11184}, year={2021}, doi={10.1609/aaai.v35i12.17333}}",
 "zhu2022fair": "@inproceedings{zhu2022fair, author={Zhu, K. and Fioretto, F. and Van Hentenryck, P.}, title={Post-processing of differentially private data: a fairness perspective}, booktitle={Proceedings of the Thirty-First International Joint Conference on Artificial Intelligence}, pages={4029--4035}, year={2022}, doi={10.24963/ijcai.2022/559}}",
 "vaidya2013": "@inproceedings{vaidya2013, author={Vaidya, J. and Shafiq, B. and Basu, A. and Hong, Y.}, title={Differentially private naive {Bayes} classification}, booktitle={2013 IEEE/WIC/ACM International Conferences on Web Intelligence and Intelligent Agent Technology}, pages={571--576}, year={2013}, doi={10.1109/WI-IAT.2013.80}}",
 "wasserman2010": "@article{wasserman2010, author={Wasserman, L. and Zhou, S.}, title={A statistical framework for differential privacy}, journal={Journal of the American Statistical Association}, volume={105}, number={489}, pages={375--389}, year={2010}, doi={10.1198/jasa.2009.tm08651}}",
 "kairouz2015": "@inproceedings{kairouz2015, author={Kairouz, P. and Oh, S. and Viswanath, P.}, title={The composition theorem for differential privacy}, booktitle={Proceedings of the 32nd International Conference on Machine Learning}, series={Proceedings of Machine Learning Research}, volume={37}, pages={1376--1385}, year={2015}}",
 "dong2022": "@article{dong2022, author={Dong, J. and Roth, A. and Su, W. J.}, title={Gaussian differential privacy}, journal={Journal of the Royal Statistical Society Series B}, volume={84}, number={1}, pages={3--37}, year={2022}}",
 "howe2017": "@misc{howe2017, author={Howe, B. and Stoyanovich, J. and Ping, H. and Herman, B. and Gee, M.}, title={Synthetic data for social good}, howpublished={Bloomberg Data for Good Exchange; arXiv:1710.08874}, year={2017}}",
}
keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
added = [k for k in new if k not in keys]
bib = bib.rstrip() + "\n" + "\n".join(new[k] for k in added) + "\n"
p.write_text(bib, encoding="utf-8")
print("bib entries added:", added or "none")
