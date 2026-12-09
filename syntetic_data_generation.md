# Matériel complémentaire — CO-MODL

Ce document complète l'article *« Estimation de l'interaction additive causale sous covariate shift : une approche bayésienne »* (`article_finalV2.tex`). Il reprend en détail les éléments qui ont été résumés ou retirés de la version soumise (limite de 8 pages) : le cadre causal complet, un exemple numérique du critère **CO-MODL**, ainsi que le protocole expérimental complet (génération, estimateurs et métriques) avec les figures associées. Le code source est disponible à l'adresse <https://github.com/UData-Orange/co-modl/>.

## 1. Cadre du problème (version complète)

### 1.1 Observations et traitements

Nous considérons un échantillon de $n$ individus indexés par $i=1,\ldots,n$. Chaque individu est décrit par :

- un vecteur de covariables $X_i \in \mathcal{X}$ ;
- deux traitements binaires $A_i, B_i \in \{0,1\}$ ;
- un résultat binaire observé $Y_i \in \{0,1\}$.

Les quatre paires de traitements possibles sont notées $(a,b) \in \mathcal{C} = \{00,10,01,11\}$. On note $C_{ab} = \{i \in \{1,\dots,n\} \mid (A_i, B_i) = (a,b)\}$ l'ensemble des individus ayant reçu la combinaison $(a,b)$. L'objectif est d'estimer l'effet conjoint de la paire de traitements, au-delà de la simple juxtaposition des effets individuels de $A$ et de $B$.

### 1.2 Réponses conditionnelles

Pour chaque profil de covariables $x \in \mathcal{X}$ et chaque paire de traitements $(a,b)$, nous notons la réponse moyenne conditionnelle :

$$m_{ab}(x) = \mathbb{E}\left[Y(a,b) \mid X=x\right],$$

où $Y(a,b)$ désigne le résultat potentiel qui aurait été observé si l'individu avait reçu la paire $(a,b)$. La quantité $m_{ab}(x)$ représente donc la probabilité conditionnelle d'obtenir un résultat positif ($Y=1$) pour un profil $x$ sous le régime $(a,b)$.

### 1.3 Delta d'interaction local

Le delta d'interaction mesure l'écart entre l'effet conjoint de deux traitements et la somme de leurs effets individuels. Il permet de quantifier une éventuelle synergie ou un antagonisme entre les traitements.

À covariables fixées $X=x$, l'effet du traitement $A$ seul ($\tau_A(x)$), l'effet du traitement $B$ seul ($\tau_B(x)$) et l'effet conjoint des deux traitements ($\tau_{AB}(x)$) par rapport au groupe témoin $(0,0)$ sont définis par :

$$\tau_A(x) = m_{10}(x) - m_{00}(x), \qquad \tau_B(x) = m_{01}(x) - m_{00}(x), \qquad \tau_{AB}(x) = m_{11}(x) - m_{00}(x).$$

L'interaction additive locale est alors définie par :

$$\delta(x) = \tau_{AB}(x) - \tau_A(x) - \tau_B(x).$$

En substituant les effets par leurs expressions respectives, nous obtenons :

$$\delta(x) = \bigl(m_{11}(x) - m_{00}(x)\bigr) - \bigl(m_{10}(x) - m_{00}(x)\bigr) - \bigl(m_{01}(x) - m_{00}(x)\bigr) = m_{11}(x) - m_{10}(x) - m_{01}(x) + m_{00}(x).$$

Une valeur positive de $\delta(x)$ indique une synergie locale (sur-additivité), tandis qu'une valeur négative traduit une interaction antagoniste (sous-additivité). Lorsque $\delta(x)=0$, les effets des deux traitements sont strictement additifs pour le profil $x$.

### 1.4 Interaction globale et population de référence

Pour obtenir une mesure synthétique à l'échelle d'une population cible, l'interaction locale $\delta(x)$ doit être agrégée selon une distribution de référence explicite notée $\rho_{\mathrm{ref}}$. Le delta d'interaction global cible $\Delta^{\mathrm{ref}}$ est ainsi défini par :

$$\Delta^{\mathrm{ref}} = \int_{\mathcal{X}} \delta(x)\rho_{\mathrm{ref}}(x)\,dx.$$

Le choix de $\rho_{\mathrm{ref}}$ fait partie de la définition de l'estimand : il peut s'agir de la population globale, d'une population éligible aux traitements, ou encore de la population effectivement traitée. Dans le cadre expérimental de l'article, où $\mathcal{X} = [0,1]$, la population de référence choisie est celle des individus ayant reçu les deux traitements :

$$\rho_{\mathrm{ref}}(x) = p(x \mid A=1, B=1).$$

Ce choix correspond à la question : la combinaison des deux traitements est-elle bénéfique, en moyenne, pour les individus qui l'ont effectivement reçue lors de l'expérimentation ?

### 1.5 Covariate shift

Dans les données observationnelles, la distribution des covariables diffère généralement entre les paires de traitement. Notons $\rho_{ab}(x) = \Pr(X=x \mid A=a, B=b)$ la densité conditionnelle des covariables dans la paire $(a,b)$.

Lorsque les densités $\rho_{ab}(x)$ ne sont pas identiques, le calcul d'un contraste naïf à partir des moyennes marginales non ajustées agrège deux composantes distinctes :

1. la véritable interaction causale entre les traitements ;
2. un biais de sélection résultant des différences de composition démographique entre les paires.

Ce phénomène correspond au problème d'assignation non aléatoire (*non-random assignment*) identifié en uplift modeling (Rafla, Voisine et Crémilleux, 2022).

### 1.6 Hypothèses d'identification

L'identification causale de l'interaction additive repose sur trois hypothèses classiques :

1. **Cohérence et non-interférence (SUTVA)** : le résultat observé coïncide avec le résultat potentiel correspondant au traitement reçu ($Y_i = Y_i(A_i, B_i)$), sans interférence entre les unités.
2. **Ignorabilité conditionnelle** : l'assignation aux traitements est indépendante des résultats potentiels conditionnellement aux covariables :
   $$\{Y(a,b)\}_{a,b\in\{0,1\}} \perp\!\!\!\perp (A,B) \mid X.$$
3. **Positivité** : pour tout $x \in \mathcal{X}$ tel que $\rho_{\mathrm{ref}}(x) > 0$ et pour tout $(a,b) \in \mathcal{C}$ :
   $$\Pr(A=a, B=b \mid X=x) > 0.$$

Sous ces hypothèses, $\mathbb{E}[Y \mid X=x, A=a, B=b] = m_{ab}(x)$, garantissant l'identifiabilité de $\delta(x)$ et de $\Delta^{\mathrm{ref}}$.

## 2. Méthode CO-MODL — exemple numérique illustratif

Pour illustrer le calcul du critère présenté dans l'article (équation du critère bayésien hiérarchique), considérons un cas jouet avec $R=2$ parties initiales $\{z_1, z_2\}$ regroupées en une seule région $h$ ($|\mathcal{G}|=1$), et les 4 paires de traitement $\mathcal{C}=\{00,10,01,11\}$ groupées en 2 blocs : $C_{h,1}=\{00,10\}$ et $C_{h,2}=\{01,11\}$ ($G_h=2$).

Supposons les effectifs observés suivants (répartis sur $z_1$ et $z_2$ confondus, puisque $|\mathcal{G}|=1$) :

| Bloc | $N^h_g$ (effectif) | $N^h_{g1}$ (positifs) |
|---|---|---|
| $C_{h,1}=\{00,10\}$ | 500 | 150 |
| $C_{h,2}=\{01,11\}$ | 500 | 260 |

Le terme de vraisemblance pour chaque bloc utilise le coefficient binomial $\binom{N^h_g}{N^h_{g1}}$ :

- Bloc 1 : $\log\binom{500}{150} + \log(501)$
- Bloc 2 : $\log\binom{500}{260} + \log(501)$

Le terme de prior comptabilise, entre autres, $\log\mathcal{B}(2,1) = \log 1 = 0$ (une seule partition possible d'un ensemble à 1 élément trivial ici car $|\mathcal{G}|=1$), et $\log\mathcal{B}(4,2)$, le nombre de Stirling de seconde espèce pour partitionner les 4 paires de traitement en 2 blocs non vides ($\mathcal{B}(4,2)=7$).

Le critère total $\mathrm{Crit}(\mathcal{M})$ est alors la somme de ces termes de prior et de vraisemblance (équation 4 de l'article). Pour sélectionner le modèle optimal, ce calcul est répété pour chacune des $15$ partitions possibles de $\mathcal{C}$ (nombre de Bell $B_4=15$) et pour chaque regroupement candidat des parties initiales en régions, et le modèle de critère minimal est retenu. Cet exemple jouet illustre comment le regroupement de paires au taux de réponse proche (comme potentiellement $\{00,10\}$ vs $\{01,11\}$ s'ils reflètent surtout l'effet principal de $B$) réduit la longueur de description par rapport à la partition triviale à 4 blocs, tant que l'écart entre les taux de réponse agrégés par bloc le justifie.

## 3. Génération des données synthétiques (protocole complet)

Nous concevons un protocole synthétique où la vérité terrain de $\delta(x)$ est contrôlée tout en introduisant un *covariate shift* paramétrable entre les quatre paires de traitement. L'objectif est de pouvoir faire varier indépendamment la structure spatiale de l'interaction et l'intensité du décalage de distribution.

L'espace $\mathcal{X}=[0,1]$ est divisé en $I=10$ zones de largeur égale. Pour chaque paire $(a,b)\in\mathcal{C}$, la fonction de réponse théorique est donnée par

$$p_{ab}(x) = \mu_{ab} + c_{ab}\widetilde{P}_{k_{ab}}(x), \qquad x\in[0,1],$$

où $\widetilde{P}_{k}$ est un polynôme de Legendre centré et réduit sur $[0,1]$. Le degré $k_{ab}$ est tiré uniformément dans $\{1,\ldots,5\}$ et le coefficient $c_{ab}$ uniformément dans $[-\varepsilon_{ab},\varepsilon_{ab}]$, avec

$$\varepsilon_{ab}=\min(\mu_{ab},1-\mu_{ab}).$$

La contrainte sur $c_{ab}$ garantit que $p_{ab}(x)\in[0,1]$. Les polynômes de Legendre permettent de générer des variations spatiales contrôlées tout en conservant une moyenne fixée par $\mu_{ab}$. Le tirage aléatoire du degré et de l'amplitude permet d'obtenir des fonctions de réponse de complexité variable.

La figure ci-dessous présente un scénario synthétique où l'interaction locale $\delta(x)$ alterne entre synergie et antagonisme sur l'intervalle $[0,1]$, avec une interaction globale nulle.

![Interaction locale théorique $\delta(x)$ et moyennes par intervalle dans un scénario avec $\Delta^{\mathrm{glob}}=0$.](./figures/fig_verite.png)

La distribution de $X$ au sein de chaque paire de traitement $(a,b)$ est influencée, sur cette grille, par un mélange :

$$q_{ab}(z) = (1-\lambda_{ab})\frac{1}{I} + \lambda_{ab}q^{\mathrm{biais}}_{ab}(z),\quad z \in \{0,\dots,9\}$$

où $\lambda_{ab}\in[0,1]$ contrôle l'intensité du *covariate shift*. La composante biaisée est générée à partir d'une distribution de Dirichlet, afin d'introduire des différences de distribution de $X$ entre les paires de traitement. Le mélange uniforme–biaisé permet de contrôler progressivement la sévérité du *covariate shift* : $\lambda_{ab}=0$ correspond à une distribution uniforme, tandis que $\lambda_{ab}=1$ correspond à la distribution biaisée. La loi de Dirichlet permet de générer des distributions pouvant être fortement concentrées sur certaines zones, créant ainsi des situations de faible recouvrement entre paires.

Pour chaque individu, une zone $z_i$ est d'abord tirée uniformément (cf. figure ci-dessous), puis $X_i$ uniformément dans cette zone. Le co-traitement $(A_i,B_i)$ est ensuite tiré selon $\pi_{ab}(z_i)=q_{ab}(z_i)/\sum_{cd}q_{cd}(z_i)$, puis la réponse est générée selon

$$Y_i \sim \mathrm{Bernoulli}\left(p_{A_iB_i}(X_i)\right).$$

![Distribution de la covariable $X$ dans les quatre paires pour une intensité de shift $\lambda_{ab}=1.0$.](./figures/fig_imbalance_bars.png)

### Configurations générées

Une configuration croise $\Delta_{\mathrm{cible}}\in\{0;0.1\}$ et $(\lambda_{00},\lambda_{10},\lambda_{01},\lambda_{11})\in\{0;0.5;1\}^4$, soit $162$ configurations. Chacune est répliquée $S=50$ fois avec une population de $N=100000$ individus, les fonctions de réponse et les densités étant retirées à chaque réplication.

Les courbes sont tracées en fonction de $\lambda_{\mathrm{global}}=\frac14\sum_{ab}\lambda_{ab}$ : chaque point est la moyenne de la métrique sur les vecteurs d'intensités de même $\lambda_{\mathrm{global}}$.

## 4. Protocole expérimental — détails des méthodes et métriques

### 4.1 Estimateurs comparés

Cinq approches sont comparées pour l'estimation de $\Delta^{\mathrm{glob}}$.

1. **Estimateur naïf non ajusté** :

   $$\widehat{\Delta}_{\mathrm{u}} = \widehat{p}^{\,\mathrm{u}}_{11} - \widehat{p}^{\,\mathrm{u}}_{10} - \widehat{p}^{\,\mathrm{u}}_{01} + \widehat{p}^{\,\mathrm{u}}_{00}, \qquad
   \widehat{p}^{\,\mathrm{u}}_{ab} = \frac{1}{|C_{ab}|} \sum_{i\in C_{ab}} Y_i.$$

2. **Homogénéisation par rééchantillonnage** : la variable $X$ est stratifiée si, pour deux paires de traitement, la différence moyenne standardisée ($\mathrm{SMD}$) ou l'écart de Kolmogorov--Smirnov ($\mathrm{KS}$) dépasse $0.1$ :

   $$\mathrm{SMD}(C_i,C_{i'}) = \frac{|\bar{X}^{(i)} - \bar{X}^{(i')}|}{\sqrt{(\hat{\sigma}^{(i)2} + \hat{\sigma}^{(i')2})/2}}, \qquad
   \mathrm{KS}(C_i,C_{i'}) = \sup_x |F^{(i)}(x) - F^{(i')}(x)|.$$

   Après rééquilibrage par tirage avec remise dans les strates, le contraste est
   $\widehat{\Delta}_{\mathrm{homo}} = \bar{Y}_{11} - \bar{Y}_{10} - \bar{Y}_{01} + \bar{Y}_{00}$.

3. **Estimateur doublement robuste (DR)** \cite{saito2019doubly} : il combine un modèle de propension et une régression de la réponse, et converge dès lors que l'un des deux modèles est correctement spécifié :

   $$\widehat{\Delta}_{\mathrm{DR}} = \widehat{p}^{\,\mathrm{DR}}_{11} - \widehat{p}^{\,\mathrm{DR}}_{10} - \widehat{p}^{\,\mathrm{DR}}_{01} + \widehat{p}^{\,\mathrm{DR}}_{00}.$$

4. **Modèle simple \comodl{}** : discrétisation standard par région, sans regroupement des paires de traitement.

5. **Modèle hiérarchique complet \comodl{}** : combinaison du regroupement spatial, du partitionnement intra-région et du regroupement des paires de traitement.

### 4.2 Métriques d'évaluation

Sur $S$ réplications, la **RMSE globale** mesure la précision de l'estimand agrégé :

$$\mathrm{RMSE} = \sqrt{\frac{1}{S} \sum_{s=1}^{S} \left( \widehat{\Delta}^{(s)} - \Delta_{\mathrm{true}}^{(s)} \right)^2}.$$

Le **taux d'erreur de signe local** évalue la fidélité du signe du delta d'interaction sur les $R$ parties :

$$\mathrm{SignErr} = \frac{1}{R} \sum_{z=1}^{R} \mathbf{1}\{ \widehat{s}_z \neq s_z \}, \qquad
\widehat{s}_z, s_z \in \{-, 0, +\},$$

où le signe est nul lorsque l'intervalle de confiance contient zéro.

## Référence

- Rafla, M., N. Voisine, et B. Crémilleux (2022). Evaluation of uplift models with non-random assignment bias. In *Proceedings of the 20th International Symposium on Intelligent Data Analysis*, Lecture Notes in Computer Science, pp. 251–263. Springer.
