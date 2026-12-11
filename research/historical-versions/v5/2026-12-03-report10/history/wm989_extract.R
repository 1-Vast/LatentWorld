# Extract raw RNA count sums only for lineages observed in an eligible triplet.
suppressPackageStartupMessages(library(Matrix))
extract_wm <- function(all_data, out) {
    md <- attr(all_data, "meta.data")
    assay <- attr(attr(all_data, "assays")$RNA, "counts")
    stopifnot(identical(rownames(md), colnames(assay)))
    routes <- list(cis=c("cistocis","cistococl2","cistodabtram"),
                   cocl2=c("cocl2tocis","cocl2tococl2","cocl2todabtram"),
                   dabtram=c("dabtramtocis","dabtramtococl2"))
    lineage <- as.character(md$Lineage)
    library <- as.character(md$OG_condition)
    valid <- grepl("^Lin[0-9]+$", lineage)
    cnt <- table(lineage[valid],library[valid])
    eligible <- rep(FALSE,nrow(cnt))
    for (key in names(routes)) {
        for (pair in combn(routes[[key]],2,simplify=FALSE)) {
            eligible <- eligible | rowSums(cnt[,c(key,pair),drop=FALSE]>0)==3
        }
    }
    keep <- valid & lineage %in% rownames(cnt)[eligible] & library %in% c(names(routes),unlist(routes))
    group <- factor(paste(library[keep],lineage[keep],sep=":"))
    indicator <- sparseMatrix(i=which(keep),j=as.integer(group),x=1,dims=c(nrow(md),nlevels(group)))
    sums <- assay %*% indicator
    pieces <- do.call(rbind,strsplit(levels(group),":",fixed=TRUE))
    metadata <- data.frame(library=pieces[,1],clone=pieces[,2],n=as.integer(table(group)))
    write.table(metadata,file.path(out,"wm989_groups.tsv"),quote=FALSE,sep="\t",row.names=FALSE)
    writeMM(sums,file.path(out,"wm989_counts.mtx"))
    writeLines(rownames(assay),file.path(out,"wm989_genes.txt"))
    stats <- c(cells=nrow(md),genes=nrow(assay),assigned=sum(valid),lineages=nrow(cnt),
               eligible_lineages=sum(eligible),eligible_cells=sum(keep),groups=nlevels(group))
    write.table(data.frame(key=names(stats),value=as.integer(stats)),file.path(out,"wm989_sizes.tsv"),
                quote=FALSE,sep="\t",row.names=FALSE)
}
if (sys.nframe()==0L) {
    args <- commandArgs(TRUE)
    load(args[1])
    extract_wm(all_data,args[2])
}
