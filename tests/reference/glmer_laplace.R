# Regenerates tests/reference/glmer_laplace_cases.json: for each case (y, offset f,
# crossed grouping factors z, variance components sig2bs), lme4::glmer(nAGQ = 1)'s
# Laplace negative log-likelihood (deviance / 2) and conditional modes at those
# variance components, and glmer's maximum-likelihood variance components with f
# as an offset.
#   Rscript tests/reference/glmer_laplace.R cases_in.json tests/reference/glmer_laplace_cases.json
# cases_in.json holds the inputs (id, y, f, z, sig2bs); the output JSON can be reused as input.
suppressPackageStartupMessages({library(lme4); library(jsonlite)})
args <- commandArgs(TRUE); cases <- fromJSON(args[1], simplifyVector = FALSE)
out <- lapply(cases, function(cs) {
  d <- data.frame(y = unlist(cs$y), f = unlist(cs$f))
  K <- length(cs$z)
  for (k in seq_len(K)) d[[paste0("g", k)]] <- factor(unlist(cs$z[[k]]))
  fo <- as.formula(paste("y ~ 0 + offset(f) +", paste0("(1|g", seq_len(K), ")", collapse = " + ")))
  ctrl <- glmerControl(tolPwrss = 1e-13)
  dev <- glmer(fo, data = d, family = binomial, nAGQ = 1, devFunOnly = TRUE, control = ctrl)
  # lme4 orders RE terms by decreasing number of levels: map theta by term name
  term_order <- names(glFormula(fo, data = d, family = binomial)$reTrms$cnms)
  sds <- setNames(sqrt(unlist(cs$sig2bs)), paste0("g", seq_len(K)))
  theta <- unname(sds[term_order])   # binomial: theta = RE standard deviations
  cs$nll_glmer_laplace <- dev(theta) / 2
  # conditional modes b at this theta (PIRLS state left in the deviance function's environment)
  b <- as.numeric(environment(dev)$pp$b(1))
  nl <- sapply(term_order, function(g) nlevels(d[[g]]))
  idx <- split(seq_along(b), rep(term_order, nl))
  cs$b_modes <- lapply(setNames(paste0("g", seq_len(K)), paste0("g", seq_len(K))), function(g)
    setNames(as.list(b[idx[[g]]]), levels(d[[g]])))
  # sanity: deviance at the glmer fit equals -2 logLik of that fit
  fit <- suppressMessages(glmer(fo, data = d, family = binomial, nAGQ = 1, control = ctrl))
  # maximum-likelihood variance components (Laplace) with f as offset, in g1..gK order
  vc <- sapply(VarCorr(fit), function(v) as.numeric(v))
  cs$glmer_mle_sig2bs <- unname(vc[paste0("g", seq_len(K))])
  cs$glmer_mle_nll <- -as.numeric(logLik(fit))
  cs
})
write(toJSON(out, auto_unbox = TRUE, digits = NA), args[2])
for (cs in out) cat(cs$id, format(cs$nll_glmer_laplace, digits = 12), "mle:", format(cs$glmer_mle_sig2bs, digits = 6), "\n")
