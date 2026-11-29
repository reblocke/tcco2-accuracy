# Current frequentist endpoint intervals on Conway's 75 archived overall summaries.
# Rscript --vanilla scripts/manuscript/overall-envelope.R /private/path/data.Rdata
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Supply Figshare v2 file 11409167 (data.Rdata).")
path <- normalizePath(args[1], mustWork = TRUE)
expected <- "7c195f92f96bce3667bd90a2a55702ad51c88c40ce3ae11772ca4d6c6ef2a935"
if ("sha256sum" %in% getNamespaceExports("tools")) {
    hash <- unname(tools::sha256sum(path))
} else {
    tool <- Sys.which("shasum")
    if (!nzchar(tool)) stop("Install shasum or use R with tools::sha256sum.")
    hash <- strsplit(system2(tool, c("-a", "256", shQuote(path)), stdout = TRUE), " ")[[1]][1]
}
if (!identical(hash, expected)) stop("Figshare data.Rdata SHA-256 mismatch.")
records <- new.env()
load(path, envir = records)
tab <- records$main
s2 <- tab[["S2*"]]
n <- tab$n
k <- nrow(tab)
v <- tab$V_bias
stopifnot(k == 75L, all(n > 1), all(s2 > 0), isTRUE(all.equal(v, s2/n)),
          isTRUE(all.equal(tab$V_logs2, 2/(n-1))))
pool <- function(y, vi) {
    w <- 1/vi
    q <- sum(w * (y-weighted.mean(y,w))^2)
    h <- (q-(length(y)-1))/(sum(w)-sum(w^2)/sum(w))
    stopifnot(h > 0) # Both DL estimates are interior on the verified archive.
    a <- 1/(vi+h)
    mu <- weighted.mean(y,a)
    list(center=mu, heterogeneity=h, variance=length(y)/(length(y)-1)*sum((a*(y-mu))^2)/sum(a)^2)
}
bias <- pool(tab$bias,v)
within <- pool(log(s2) + 1/(n-1),tab$V_logs2)
h <- bias$heterogeneity
a <- exp(within$center)
total <- a+h
w <- 1/v
p <- diag(w)-tcrossprod(w)/sum(w)
ps <- p %*% diag(v+h)
var_h <- 2*sum(diag(ps %*% ps))/sum(diag(p))^2
within_term <- a^2*within$variance/total
heterogeneity_term <- var_h/total
se <- sqrt(bias$variance+within_term+heterogeneity_term)
critical <- qt(.975,k-1)
margin <- critical*se
lo <- bias$center - 2*sqrt(total)
hi <- bias$center + 2*sqrt(total)
result <- data.frame(method="tipton_shuster_dl_eq4_12_v1", rows=k, sha256=hash,
    bias=bias$center, pooled_log_variance=within$center, tau2=h, omega2=within$heterogeneity,
    var_tau2=var_h, bias_term=bias$variance, within_term=within_term, tau_term=heterogeneity_term,
    endpoint_se=se, t_critical=critical, margin=margin, lower=lo, upper=hi,
    lower_ci_low=lo-margin, lower_ci_high=lo+margin, upper_ci_low=hi-margin, upper_ci_high=hi+margin)
write.table(result, row.names=FALSE, sep="\t", quote=FALSE)
