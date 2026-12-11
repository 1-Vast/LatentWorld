# Export the retained cells' RNA counts using the stored dgCMatrix slots directly.
# Rscript --vanilla extract_cells.R all_data_final_lineages.RData wm989_groups.tsv CELLS
extract <- function(object, group_file, out) {
    md <- attr(object, "meta.data")
    counts <- attr(attr(object, "assays")$RNA, "counts")
    dimnames <- attr(counts, "Dimnames")
    dims <- attr(counts, "Dim")
    p <- attr(counts, "p")
    i <- attr(counts, "i")
    x <- attr(counts, "x")
    stopifnot(length(dims) == 2L, length(dimnames) == 2L,
              length(dimnames[[1]]) == dims[1], length(dimnames[[2]]) == dims[2],
              identical(rownames(md), dimnames[[2]]), !anyDuplicated(rownames(md)),
              !anyDuplicated(dimnames[[1]]), all(c("Lineage", "OG_condition") %in% names(md)),
              length(p) == dims[2]+1L, p[1] == 0L, all(diff(p) >= 0L),
              p[length(p)] == length(i), length(i) == length(x))

    routes <- list(cis=c("cistocis", "cistococl2", "cistodabtram"),
                   cocl2=c("cocl2tocis", "cocl2tococl2", "cocl2todabtram"),
                   dabtram=c("dabtramtocis", "dabtramtococl2"))
    lineage <- as.character(md$Lineage)
    library <- as.character(md$OG_condition)
    assigned <- !is.na(lineage) & grepl("^Lin[0-9]+$", lineage)
    tab <- table(lineage[assigned], library[assigned])
    eligible <- rep(FALSE, nrow(tab))
    for (prefix in names(routes)) {
        for (pair in combn(routes[[prefix]], 2L, simplify=FALSE)) {
            eligible <- eligible | rowSums(tab[,c(prefix, pair),drop=FALSE] > 0L) == 3L
        }
    }
    keep <- which(assigned & lineage %in% rownames(tab)[eligible] &
                  library %in% c(names(routes), unlist(routes, use.names=FALSE)))
    cells <- data.frame(cell_id=rownames(md)[keep], library=library[keep], clone=lineage[keep],
                        stringsAsFactors=FALSE)
    groups <- read.delim(group_file, check.names=FALSE, colClasses="character")
    stopifnot(all(c("library", "clone", "n") %in% names(groups)), length(keep) > 0L,
              !anyNA(cells), !any(grepl("[\t\r\n]", cells$cell_id)),
              !any(grepl("[\t\r\n]", dimnames[[1]])))
    key <- paste(groups$library, groups$clone, sep=":")
    group <- match(paste(cells$library, cells$clone, sep=":"), key)
    stopifnot(!anyDuplicated(key), !anyNA(group),
              identical(tabulate(group, nrow(groups)), as.integer(groups$n)))

    dir.create(out, recursive=TRUE, showWarnings=FALSE)
    put <- function(name) file.path(out, name)
    write.table(cells, put("cells.tsv"), sep="\t", row.names=FALSE, quote=FALSE, fileEncoding="UTF-8")
    stopifnot(file.copy(group_file, put("groups.tsv"), overwrite=TRUE))
    writeLines(enc2utf8(dimnames[[1]]), put("genes.txt"), useBytes=TRUE)
    indptr <- c(0, cumsum(as.double(p[keep+1L]-p[keep])))
    stopifnot(tail(indptr, 1) <= .Machine$integer.max)
    writeBin(as.integer(indptr), put("indptr.i32"), size=4L, endian="little")
    indices <- file(put("indices.i32"), "wb")
    on.exit(close(indices), add=TRUE)
    values <- file(put("counts.i32"), "wb")
    on.exit(close(values), add=TRUE)
    for (start in seq.int(1L, length(keep), by=256L)) {
        cols <- keep[start:min(start+255L, length(keep))]
        nz <- unlist(Map(function(a,b) if (b>a) seq.int(a+1L, b) else integer(),
                         p[cols], p[cols+1L]), use.names=FALSE)
        ix <- i[nz]
        v <- x[nz]
        stopifnot(all(ix >= 0L & ix < dims[1]), all(is.finite(v) & v >= 0 &
                  v == floor(v) & v <= .Machine$integer.max))
        writeBin(as.integer(ix), indices, size=4L, endian="little")
        writeBin(as.integer(v), values, size=4L, endian="little")
    }
    info <- data.frame(source_cells=nrow(md), genes=dims[1], assigned_cells=sum(assigned),
                       observed_lineages=nrow(tab), eligible_lineages=sum(eligible),
                       retained_cells=length(keep), groups=nrow(groups), retained_nnz=tail(indptr, 1))
    write.table(info, put("extraction.tsv"), sep="\t", row.names=FALSE, quote=FALSE)
    print(info, row.names=FALSE)
}

if (sys.nframe() == 0L) {
    args <- commandArgs(TRUE)
    if (length(args) != 3L) stop("Usage: extract_cells.R RDATA HISTORICAL_GROUPS_TSV OUT_DIR")
    data <- new.env(parent=baseenv())
    loaded <- load(args[1], envir=data)
    stopifnot("all_data" %in% loaded)
    extract(data$all_data, args[2], args[3])
}
