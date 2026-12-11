# Pool all observed midpoint RNA clones, independently of any late observations.
args <- commandArgs(TRUE)
stopifnot(length(args) == 2L)
data <- new.env(parent=baseenv())
load(args[1], envir=data)
out <- args[2]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
md <- attr(data$all_data, "meta.data")
counts <- attr(attr(data$all_data, "assays")$RNA, "counts")
dn <- attr(counts, "Dimnames")
p <- attr(counts, "p")
i <- attr(counts, "i")
x <- attr(counts, "x")
stopifnot(identical(rownames(md), dn[[2]]), !anyDuplicated(dn[[1]]), p[1L] == 0L,
          length(p) == nrow(md)+1L, tail(p, 1L) == length(i), length(x) == length(i))
clone <- as.character(md$Lineage)
condition <- as.character(md$OG_condition)
cut <- which(!is.na(clone) & grepl("^Lin[0-9]+$", clone) &
             condition %in% c("cis", "cocl2", "dabtram"))
found <- split(cut, paste(condition[cut], clone[cut], sep=":"))
groups <- found[lengths(found) >= 4L]
stopifnot(length(groups) > 0L)
writeLines(enc2utf8(dn[[1]]), file.path(out, "genes.txt"), useBytes=TRUE)
meta <- data.frame(prefix=character(), clone=character(), left=integer(), right=integer())
set.seed(20261211L)
pool <- function(columns) {
    nz <- unlist(Map(function(a,b) if (b > a) seq.int(a+1L, b) else integer(),
                     p[columns], p[columns+1L]), use.names=FALSE)
    result <- integer(length(dn[[1]]))
    by_gene <- rowsum(x[nz], i[nz]+1L, reorder=FALSE)
    stopifnot(all(by_gene >= 0 & is.finite(by_gene) & by_gene == floor(by_gene)),
              max(by_gene) <= .Machine$integer.max)
    result[as.integer(rownames(by_gene))] <- as.integer(by_gene)
    result
}
path <- file(file.path(out, "umi.i32"), "wb")
for (group in groups) {
    shuffled <- sample(group)
    n <- length(shuffled)
    left <- seq_len(n %/% 2L)
    writeBin(pool(shuffled[left]), path, size=4L, endian="little")
    writeBin(pool(shuffled[-left]), path, size=4L, endian="little")
    meta[nrow(meta)+1L,] <- list(condition[group[1L]], clone[group[1L]], length(left), n-length(left))
}
close(path)
write.table(meta, file.path(out, "groups.tsv"), sep="\t", row.names=FALSE, quote=FALSE)
print(list(raw_cells=nrow(md), cut_cells=length(cut), cut_groups=length(found),
           admitted_cells=sum(lengths(groups)), admitted_groups=length(groups)))
