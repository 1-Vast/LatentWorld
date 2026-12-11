# Read the public SingleCellExperiment payload from a binary stdin pipe.
# The archived sparse slots can be read without loading its Bioconductor classes.
o <- readRDS(gzcon(file("stdin", "rb")))
stopifnot(identical(as.character(attr(o, "class")), "SingleCellExperiment"))
assays <- get("data", attr(attr(o, "assays"), ".xData"), inherits = FALSE)
x <- attr(assays, "listData")[["counts"]]
stopifnot(identical(as.character(attr(x, "class")), "dgCMatrix"))
cols <- attr(attr(o, "colData"), "listData")
rows <- attr(attr(attr(o, "rowRanges"), "elementMetadata"), "listData")
symbols <- rows[["Symbol"]]
stopifnot(identical(as.character(rows[["ID"]]), attr(x, "Dimnames")[[1]]))
genes <- list(
  cycle = c("MKI67", "TOP2A", "PCNA", "UBE2C", "CDK1", "CCNB1", "AURKB", "BIRC5"),
  damage = c("CDKN1A", "GADD45A", "MDM2", "DDB2", "RRM2B", "XPC", "SESN1", "BTG2"),
  stress = c("ATF3", "DDIT3", "HSPA5", "HERPUD1", "XBP1", "HMOX1", "PPP1R15A", "DNAJB9"),
  epithelial = c("EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN3", "CLDN4", "TACSTD2"),
  mesenchymal = c("VIM", "FN1", "ZEB1", "ZEB2", "SNAI2", "ITGA5", "CDH2", "TGFBI")
)
active <- unlist(genes, use.names = FALSE)
stopifnot(length(symbols) == attr(x, "Dim")[[1]],
          length(cols$Barcode) == attr(x, "Dim")[[2]],
          !anyDuplicated(cols$Barcode),
          all(active %in% symbols),
          !anyDuplicated(symbols[symbols %in% active]))
i <- attr(x, "i")
p <- attr(x, "p")
counts <- attr(x, "x")
sample_total <- diff(c(0, cumsum(counts))[p + 1])
stopifnot(all(sample_total > 0))
j <- rep(seq_len(length(p) - 1), diff(p))
target <- match(i + 1, match(active, symbols))
selected <- !is.na(target)
small <- matrix(0, length(active), length(sample_total))
small[cbind(target[selected], j[selected])] <- log1p(10000 * counts[selected] / sample_total[j[selected]])
program <- function(k) colMeans(small[match(k, active), , drop = FALSE])
out <- data.frame(Barcode = cols$Barcode, sample = cols$id, lapply(genes, program))
write.table(out, stdout(), sep = "\t", row.names = FALSE, quote = FALSE)
