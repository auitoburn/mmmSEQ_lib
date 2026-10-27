# Version 0.1, 2022
# (c) Rahul Siddharthan, 2023
# Run with -h for options
# Licence: MIT

# struct containing global params
# all changes made to iterate_EM_HM! and can be applied to remaning iterate functions
# enter motif length manually at LENGTH

mutable struct Params
	min::Int64
	pos::Vector{Int64}
	seqlen::Vector{Int64}
	rcomp::Vector{Bool} #if rcomp[n] then reverse complement for the sequence
	wlength::Int64 # max expected motif length
	minclustsize::Int64
	mlength::Int64 # small sliding window
	c::Float64
	µ₀::Float64
	β₀::Float64
	a₀::Float64
	b₀::Float64
	rows_c::Array{Int64,2} # this will store the raw *categorical* rows being clustered
	nrows::Int64 # number of rows, in total
	rowcluster::Vector{Int64} # says which cluster n'th row belongs to
	# 0 = not clustered (temporarily popped)
	datavec_c::Vector{Int64}
	typevec::Vector{Int64} # only for categorical, = k = #categories
	# used by clusterLikelihood, avoid reallocating 
	lrow_c::Int64 # length of categorical row
	maxnclust::Int64
	nclust::Int64 # if you want to specify exactly how many clusters needed
	quiet::Bool
	debug::Bool
	beta::Float64 # in sampleClusters to reduce bias, beta < 1
	niter::Int64 # in sampleClusters
end


# row struct no longer needed?        
#mutable struct  Row # a row of heterogeneous data
#    rowindex::Int64 # the line corresponding to the row data
#    clustid::Int64 #used in output
#end

mutable struct Cluster
	rows::Vector{Bool} # if rows[n] then n is in this cluster
	#   pos::Vector{Int64} # motif start positions
	#   rcomp::Vector{Bool} #if rcomp[n] then reverse complement for the sequence
	nrows::Int64
	clustid::Int64 # unique ID for each cluster
	xm::Vector{Float64} # to calculate normal-gamma parameters, pre-stored
	Σx²::Vector{Float64} # to calculate normal-gamma parameters, pre-stored    
	μ::Vector{Float64} # normal-gamma parameters, vector of length glob.typevec, 
	β::Vector{Float64}
	a::Vector{Float64}
	b::Vector{Float64}
	Λ::Vector{Float64} # = (a*β)/b/(β+1)
	Λfac::Vector{Float64} # = π^(-0.5)*gammarat*(Λ/2/a)^0.5
	counts::Array{Float64,2} # dirichlet counts, height k = maximum in typevec,
	# length = glob.lrow_c
end

function posteriorParamsNG(X::SubArray{Float64, 1, Vector{Float64}, Tuple{UnitRange{Int64}}, true},glob::Params)
	# X = vector of observations 
	# given prior parameters and a vector of data,
	# this calculates posterior parameters 
	# to be used in calculating the likelihood
	μ₀, β₀, a₀, b₀ = glob.μ₀, glob.β₀, glob.a₀, glob.b₀ 
	if length(X)==0
		return μ₀, β₀, a₀, b₀ 
	else
		n = length(X)
		xm = sum(X)/n
		µn = (β₀*μ₀ + n*xm)/(β₀+n)
		βn = β₀ + n
		an = a₀ + n/2
		bn = b₀ + sum([(X[i]-xm)^2 for i in 1:n])/2 + (β₀*n*(xm-µ₀)^2)/2/(β₀+n)
		return µn, βn, an, bn
	end
end

function log_posterior_predictive_NG(x::Float64,µ::Float64,β::Float64,
		a::Float64,b::Float64,Λ::Float64,
	Λfac::Float64) # the parameters need to be calculated using posteriorParamsNG 
	# Λ = (a*β)/b/(β+1)
	# gammarat = exp(loggamma(a+0.5)-loggamma(a))
	# Λfac = log(π^(-0.5)*gammarat*(Λ/2/cl.a[i])^0.5)
	return Λfac- (a+0.5)*log(1+(Λ*(x-µ)^2)/2/a)
end


function log_marginal_likelihood_NG(cl::Cluster,i::Int64,glob::Params)
	μ₀ = glob.µ₀
	β₀ = glob.β₀
	a₀ = glob.a₀
	b₀ = glob.b₀
	n = cl.nrows
	µn = cl.μ[i]
	βn = cl.β[i]
	an = cl.a[i]
	bn = cl.b[i]
	gammarat = loggamma(an)-loggamma(a₀)
	return gammarat + a₀*log(b₀) - an*log(bn) + 0.5*log(β₀/βn) -n/2*log(2*π)
end



function log_marginal_likelihood_dirichlet(cl::Cluster, i::Int64, glob::Params)
	counts = @view cl.counts[:,i]
	k = glob.typevec[i]
	c = glob.c
	ll = lgamma(4*c) - 4*lgamma(c) - lgamma(cl.nrows+4*c)
	for m in 1:4
		ll += lgamma(counts[m]+c)
	end
	return ll
end


#read tabular data
function parse_csv_line_floats(l)
	return [parse(Float64,x) for x in split(l,",")]
end

function parseIorF(x)
	if occursin(".",x)
		return parse(Float64,x)
	else
		return parse(Int64,x)
	end
end

function parse_csv_line_mixed(l)
	tokens = split(l,",")
	parsed_c = Int64[]
	parsed_n = Float64[]
	for t in tokens
		if occursin(".",t)
			push!(parsed_n,parse(Float64,t))
		else
			push!(parsed_c,parse(Int64,t))
		end
	end
	return parsed_c, parsed_n
end

function get_typevec(rows_c) # only for categorical
	typevec::Vector{Int64} = Int64[]
	for n = 1:length(@view rows_c[:,1])
		push!(typevec,maximum(@view rows_c[n,:]))
	end
	return typevec
end



# return a cluster with no sequences in it
# clustid = 0 for null cluster, set it to something else for actual cluster
# FIXME
function setupNullCluster(glob::Params)
	xmvec = [0.0 for i in 1:0]
	Σx²vec = [0.0 for i in 1:0]    
	μvec = [glob.μ₀ for i in 1:0]
	βvec = [glob.β₀ for i in 1:0]
	avec = [glob.a₀ for i in 1:0]
	bvec = [glob.b₀ for i in 1:0]
	Λ = (glob.a₀*glob.β₀)/glob.b₀/(glob.β₀+1)
	gammarat = exp(loggamma(glob.a₀+0.5)-loggamma(glob.a₀))
	Λfac = π^(-0.5)*gammarat*(Λ/2/glob.a₀)^0.5    
	Λvec = [Λ for i in 1:0]
	Λfacvec = [log(Λfac) for i in 1:0]
	#   posvec = [0 for i in 1:0]
	#   rcompvec = [false for i in 1:0]
	if glob.lrow_c > 0
		cvec = zeros(Float64,maximum(glob.typevec),glob.wlength)
	else
		cvec = zeros(Float64,1,1)
	end
	return Cluster([false for i=1:glob.nrows],0, 0, xmvec,Σx²vec,μvec,βvec,avec,bvec,Λvec,Λfacvec,cvec)
end

# given an array of sequences, initialize parameters with seq cluster in one seq
function initParams!(Min::Int64,len::Vector{Int64},rowlist_c::Array{Int64,2},glob::Params)
	glob.min = Min
	glob.wlength = 30  #LENGTH
	glob.mlength = 6
	glob.seqlen = len
	glob.typevec = get_typevec(rowlist_c)
	glob.lrow_c = length(glob.typevec)
	if glob.lrow_c>0
		glob.nrows = length(@view rowlist_c[1,:])
	end
	glob.datavec_c = [0 for i in 1:glob.nrows]
	glob.rows_c = rowlist_c
	glob.pos,glob.rcomp= pick_start(glob) 	
	cl = setupNullCluster(glob)
	cl.clustid = 1
	cl.nrows = 0
	glob.rowcluster = [0 for i in 1:glob.nrows]    
	for n in 1:glob.nrows
		pushCluster!(cl,n,glob)
	end
	return cl
end

# float or int
is_a_num(x) = isa(tryparse(Float64,x),Number) 

# float not int
is_a_float(x) = isa(tryparse(Float64,x),Number) && !isa(tryparse(Int64,x),Number)

function indexin_str(token::SubString{String},stringlist::Vector{SubString{String}})
	for n = 1:length(stringlist)
		if token==stringlist[n]
			return n
		end
	end
	return 0
end

function read_fasta(filename::String)
	seqs = Vector{Vector{Int}}()
	current = Int[]
	for line in eachline(filename)
		isempty(line) && continue
		if line[1] == '>'
			if !isempty(current)
				push!(seqs, current)
				current = Int[]
			end
		else
			for base in line
				val =
				base == 'A' || base == 'a' ? 1 :
				base == 'C' || base == 'c' ? 2 :
				base == 'G' || base == 'g' ? 3 :
				base == 'T' || base == 't' ? 4 :
				base == 'N' || base == 'n' ? -1 :
				error("Unknown FASTA character: $base")
				push!(current, val)
			end
		end
	end
	if !isempty(current)
		push!(seqs, current)
	end
	len = length.(seqs)
	Min = minimum(len)
	Max = maximum(len)
	nrows = length(seqs)
	rows = fill(-1, Max, nrows)
	for n in 1:nrows
		seq = seqs[n]
		@inbounds for i in eachindex(seq)
			rows[i,n] = seq[i]
		end
	end
	return rows, Min, len
end

function init_default(filename, typestring, forcefloat,excludelast)
	glob = Params(0,# min line length		    
		      [0],#pos
		      [0],#seqlen
		      rand(Bool,2), #rcomp
		      0, #wlength
		      0,# minclustsize
		      0, #mlength
		      0.5, # c
		      0.0, # μ₀
		      0.5, # β₀
		      0.5, # a₀
		      0.5, # b₀
		      zeros(Int64,2,2), # rows_c
		      0,  # nrows
		      [0], # rowcluster
		      [0], # datavec_c
		      [0], #typevec
		      0, #lrow_c
		      0, #maxnclust
		      0, #nclust
		      true, #quiet
		      false, #debug
		      0.5, #beta
		      10 #niter
		      )
	rows,min,len = read_fasta(filename)
	cl = initParams!(min, len, rows, glob)
	return glob, cl
end

function updateClusterParams_full_one!(clusters::Vector{Cluster},glob::Params)
	wlength = glob.wlength
	pos = glob.pos
	seqlen = glob.seqlen
	rcomp = glob.rcomp
	rowcluster = glob.rowcluster
	#=
	@inbounds for i in 1:length(clusters)
	for j in 1:wlength
	for k=1:4
	clusters[i].counts[k,j] = 0
	end
	end
	end
	=#
	for i in eachindex(clusters)
		fill!(clusters[i].counts,0.0)
	end
	for i=1:glob.nrows
		cl_num = rowcluster[i]
		seq = @view glob.rows_c[:,i]
		p = pos[i]
		len = seqlen[i]
		counts = clusters[cl_num].counts
		if rcomp[i]
			for j=1:wlength
				id = p+wlength-j
				if 1 <= id <= len
					@inbounds counts[5-seq[id],j] +=1		    	   
				else
					@inbounds for l in 1:4
						counts[l,j]+=0.25
					end
				end
			end
		else
			for j=1:wlength
				id = p+j-1
				if 1 <= id <= len
					@inbounds counts[seq[id],j] +=1		               
				else
					@inbounds for l in 1:4
						counts[l,j]+=0.25
					end
				end
			end
		end
	end

end
function updateClusterParams_full!(cl::Cluster,glob::Params)
	wlength=glob.wlength
	pos=glob.pos
	seqlen=glob.seqlen
	@inbounds for i in 1:wlength
		for k=1:4
			cl.counts[k,i] = 0
		end
	end
	for i=1:glob.nrows
		if cl.rows[i]
			if glob.rcomp[i]
				for j=1:wlength
					if 1 <= pos[i]+wlength-j <= seqlen[i]
						cl.counts[5-glob.rows_c[pos[i]+wlength-j,i],j] +=1		    	   
					else
						for l in 1:4
							cl.counts[l,j]+=0.25
						end
					end
				end
			else
				for j=1:wlength
					if 1 <= pos[i]+j-1 <= seqlen[i]
						cl.counts[glob.rows_c[pos[i]+j-1,i],j] +=1		               
					else
						for l in 1:4
							cl.counts[l,j]+=0.25
						end
					end
				end
			end
		end
	end

end



# note change: this is called BEFORE adding/removing row to cluster
# pop==true means removing row, pop==false means adding row
function updateClusterParams!(cl::Cluster,glob::Params,nrow::Int64,ispop::Bool)
	wlength = glob.wlength
	pos = glob.pos[nrow]
	seqlen = glob.seqlen[nrow]
	seq = @view glob.rows_c[:,nrow]
	counts = cl.counts
	rcomp = glob.rcomp[nrow]
	if ispop
		if rcomp
			for j=1:wlength
				id = pos+wlength-j
				if 1 <= id <= seqlen
					@inbounds counts[5-seq[id],j] -=1
				else
					@inbounds for l in 1:4
						counts[l,j]-=0.25
					end
				end
			end
		else
			for j=1:wlength
				id = pos+j-1
				if 1 <= id <= seqlen
					@inbounds counts[seq[id],j] -=1		          
				else
					@inbounds for l in 1:4
						counts[l,j]-=0.25
					end
				end
			end
		end
	else
		if rcomp
			for j=1:wlength
				id = pos+wlength-j
				if 1 <= id <= seqlen
					@inbounds counts[5-seq[id],j] +=1	                   
				else
					@inbounds for l in 1:4
						counts[l,j]+=0.25
					end
				end
			end
		else
			for j=1:wlength
				id = pos+j-1
				if 1 <= id <= seqlen
					@inbounds counts[seq[id],j] +=1		 
				else
					@inbounds for l in 1:4
						counts[l,j]+=0.25
					end
				end
			end
		end
	end
end


# add a sequence to a cluster
function pushCluster!(cl::Cluster, nrow::Int64, glob::Params)
	if cl.rows[nrow]
		error("pushCluster!: row $nrow is already in cluster $(cl.clustid)")
	end
	if glob.rowcluster[nrow] != 0
		error("pushCluster!: row $nrow already belongs to cluster $(glob.rowcluster[nrow])")
	end
	updateClusterParams!(cl, glob, nrow, false)
	cl.rows[nrow] = true
	cl.nrows += 1
	glob.rowcluster[nrow] = cl.clustid
end

# remove sequence with id nrow from the cluster
function spliceCluster!(cl::Cluster, nrow::Int64, glob::Params)
	if !cl.rows[nrow]
		error("spliceCluster!: row $nrow is not in cluster $(cl.clustid)")
	end
	if glob.rowcluster[nrow] != cl.clustid
		error(
		      "spliceCluster!: row $nrow says cluster $(glob.rowcluster[nrow]), " *
		      "but trying to remove from $(cl.clustid)"
		      )
	end
	cl.rows[nrow] = false
	updateClusterParams!(cl, glob, nrow, true)
	cl.nrows -= 1
	glob.rowcluster[nrow] = 0
end


# given an array of sequences, set up a seq cluster
#=
function setupCluster(rowlist::Array{Float64,2},glob::Params,clustid::Int64)
cl = setupNullCluster(glob)
cl.clustid=clustid
for n in 1:length(rowlist)
r = rowlist[n]
row1 = Row(r,n,1,0)
row1.clustid=clustid
pushCluster!(cl,row1,glob)
end
return cl
end
=#
function likelihood_Dirichlet(i::Int64,counts::Array{Float64,2},j::Int64,glob::Params)
	N = @view counts[:,j]
	if N[i] < 0
		error("Negative count: N[$i] = $(N[i])")
	end
	return (N[i]+glob.c)/(sum(N)+length(N)*glob.c)
end

function likelihood_Dirichlet_shift(i::Int64,counts::Array{Float64,2},j::Int64,glob::Params)
	N = @view counts[:,j]
	if N[i] < 0
		error("Negative count: N[$i] = $(N[i])")
	end
	return N[i]+glob.c
end


function rowLikelihood_shift(row::Int64,start::Int64,terminate::Int64,cl::Cluster,glob::Params,logp::Matrix{Float64},splice::Bool)
	# typevec = same length as datarow, 0 = continuous, > 0 = categorical k-valued 
	# c = pseudocount for categorical (all categorical = same pseudocount)
	# µ0 etc = parameters for normal-gamma prior (same for all real variables)
	# returns log likelihood, not likelihood!
	c = glob.c
	len = glob.seqlen[row]
	lik = 0.0
	likR = 0.0
	likF = 0.0
	val = 0.0
	flag = true
	flag_temp = true
	index = 0
	wlength = glob.wlength
	pos = glob.pos[row]
	rcomp = glob.rcomp[row]
	seq = @view glob.rows_c[:,row]
	logp_out = log(0.25)
	#logp = Matrix{Float64}(undef, 4, wlength)
	if splice
		D = log(cl.nrows - 1 + 4*c)
		for i in 1:wlength
			M = @view cl.counts[:,i]
			if rcomp
				if 1 <= pos+wlength-i <= len
					base = @inbounds 5-seq[pos+wlength-i]
					@inbounds for j in 1:4
						if j == base
							logp[j,i] = log(M[j] - 1 + c) - D                               
						else
							logp[j,i] = log(M[j] + c) - D
						end
					end
				else
					@inbounds for j in 1:4
						logp[j,i] = log(M[j] - 0.25 + c) - D
					end		
				end                        
			else
				if 1<= pos+i-1 <=len
					base = @inbounds seq[pos+i-1]
					@inbounds for j in 1:4
						if j == base
							logp[j,i] = log(M[j] - 1 + c) - D
						else
							logp[j,i] = log(M[j] + c) - D
						end
					end
				else
					@inbounds for j in 1:4
						logp[j,i] = log(M[j] - 0.25 + c) - D
					end
				end
			end
		end
	end
	for i in 1:wlength
		if 1 <= start+wlength-i <= len
			#likR += log(likelihood_Dirichlet_shift(5-glob.rows_c[start+wlength-i,row],cl.counts,i,glob)) - N[i]
			likR += logp[5-seq[start+wlength-i],i]
		else
			likR +=logp_out
		end
	end
	for i in start:start+wlength-1
		if 1 <= i <= len
			#likF += log(likelihood_Dirichlet_shift(glob.rows_c[i,row],cl.counts,i-start+1,glob)) - N[i-start+1]
			likF += logp[seq[i],i-start+1] 
		else
			likF += logp_out
		end
	end
	if likR>likF
		lik_temp = likR
		flag_temp = true
		index = start
	else
		lik_temp = likF
		flag_temp = false
		index = start
	end

	for j in start+1:terminate
		likR = 0.0
		likF = 0.0
		if 1 <= j && j+wlength-1 <= len
			@inbounds for i in 1:wlength  
				id = j+wlength-i
				likR +=logp[5-seq[id],i]
				likF += logp[seq[id],wlength-i+1]
			end
		else
			for i in 1:wlength
				if 1 <= j+wlength-i <= len
					#likR += log(likelihood_Dirichlet_shift(5-glob.rows_c[j+wlength-i,row],cl.counts,i,glob)) - N[i]
					id = j+wlength-i
					likR += logp[5-seq[id],i]
					likF += logp[seq[id],wlength-i+1]
				else
					likR += logp_out
					likF += logp_out
				end
			end               
		end
		if likR>likF
			val = likR
			flag = true
		else
			val = likF
			flag = false
		end
		if lik_temp<val
			lik_temp = val
			flag_temp = flag
			index = j
		end

	end

	return lik_temp, flag_temp, index
end
function rowLikelihood_one(row::Int64, cl::Cluster, glob::Params, logp::Matrix{Float64}, splice::Bool)
	# typevec = same length as datarow, 0 = continuous, > 0 = categorical k-valued 
	# c = pseudocount for categorical (all categorical = same pseudocount)
	# µ0 etc = parameters for normal-gamma prior (same for all real variables)
	# returns log likelihood, not likelihood!
	c = glob.c
	lik = 0.0
	rcomp = glob.rcomp[row]
	wlength = glob.wlength
	pos = glob.pos[row]
	len = glob.seqlen[row]
	seq = @view glob.rows_c[:,row]   
	logp_out = log(0.25)
	if splice
		D = log(cl.nrows - 1 + 4*c)
		counts = cl.counts
		if rcomp
			for i in 1:wlength                         
				id = pos+wlength-i
				if 1 <= id <= len
					base = @inbounds 5-seq[id]
					@inbounds lik += log(counts[base,i] - 1 + c) - D
				else
					lik +=logp_out
				end

			end
		else
			for i in 1:wlength
				id = pos+i-1
				if 1<= id <=len
					base = @inbounds seq[id]
					@inbounds lik +=log(counts[base,i] - 1 + c) - D
				else
					lik +=logp_out
				end
			end
		end
	else
		D = log(cl.nrows + 4*c)
		counts = cl.counts
		if rcomp
			for i in 1:wlength
				id = pos+wlength-i
				if 1 <= id <= len
					base = @inbounds 5-seq[id]
					@inbounds lik += log(counts[base,i] + c) - D
				else
					lik +=logp_out
				end

			end
		else
			for i in 1:wlength
				id = pos+i-1
				if 1<= id <=len
					base = @inbounds seq[id]
					@inbounds lik +=log(counts[base,i] + c) - D
				else
					lik +=logp_out
				end
			end
		end
	end
	#= 
	if isinf(lik) || isnan(lik)
	println("rowLikelihood: ",lik)
	println(row," ",glob.rows_c[:,row]," ",glob.rows_n[:,row])
	println(cl)
	error("rowLikelihood: problem")
	end
	=#
	return lik
end


function rowLikelihood(row::Int64, cl::Cluster, glob::Params)
	# typevec = same length as datarow, 0 = continuous, > 0 = categorical k-valued 
	# c = pseudocount for categorical (all categorical = same pseudocount)
	# µ0 etc = parameters for normal-gamma prior (same for all real variables)
	# returns log likelihood, not likelihood!
	c = glob.c
	lik = 0.0
	wlength=glob.wlength
	pos=glob.pos[row]
	len=glob.seqlen[row]
	seq = @view glob.rows_c[:,row]
	D = log(cl.nrows - 1 + 4*c)
	logp = Matrix{Float64}(undef, 4, wlength)
	logp_out = log(0.25)
	for i in 1:wlength
		M = @view cl.counts[:,i]
		for j in 1:4
			logp[j,i] = log(M[j] + c) - D
		end
	end
	if glob.rcomp[row]
		for i in 1:wlength
			id = pos+wlength-i
			if 1 <= id <= len
				#lik += log(likelihood_Dirichlet(5-glob.rows_c[pos[row]+wlength-i,row],cl.counts,i,glob))
				lik += logp[5-seq[id],i] 
			else 
				lik +=logp_out
			end
		end
	else
		for i in 1:wlength
			id = pos+i-1 
			if 1 <= id <= len	
				#lik += log(likelihood_Dirichlet(glob.rows_c[pos[row]+i-1,row],cl.counts,i,glob))
				lik += logp[seq[id],i]
			else
				lik += logp_out
			end
		end
	end
	if isinf(lik) || isnan(lik)
		println("rowLikelihood: ",lik)
		println(row," ",glob.rows_c[:,row]," ",glob.rows_n[:,row])
		println(cl)
		error("rowLikelihood: problem")
	end
	return lik
end



# log likelihood ratio of the sequences in cl1 (and cl2 if
# supplied) all being sampled from the *same* distributions
function clusterLikelihood(glob::Params,cl::Cluster)
	ll = 0.0
	#=
	for n = 1:glob.lrow_n
	ll += log_marginal_likelihood_NG(cl,n,glob)
	end
	=#
	for n = 1:glob.wlength
		ll += log_marginal_likelihood_dirichlet(cl,n,glob)
	end
	return ll
end


# given a list of log likelihoods, return the average of log likelihoods
# this is log(avg(exp.(l))) but pull out a factor exp(m) first where m is
# largest value
function avg_logliklist(l::Vector{Float64})
	m = maximum(l)
	return m + log(sum([exp(x-m) for x in l])/length(l))
end


function pickFromScores(scores::Vector{Float64}, beta::Float64, weights::Vector{Float64})
	# this is a log likelihood list.
	m = -Inf
	@inbounds for i in eachindex(scores)
		x = scores[i]*beta
		if m < x
			m = x
		end
	end
	total = 0.0
	@inbounds for i in eachindex(scores)
		w = exp(scores[i]*beta - m)
		weights[i] = w
		total += w
	end
	r = rand()*total

	tot = 0.0

	@inbounds for i in eachindex(weights)
		tot += weights[i]
		if r<= tot
			return i
		end
	end

	return length(weights)

	#=
	#m = maximum(scores)
	#scores1 = [exp(x-m) for x in scores]
	scores1 /= sum(scores1)
	r = rand()
	n = 1
	tot = scores1[1]
	while r > tot && n<length(scores)
	n += 1
	tot += scores1[n]
	end
	return n
	=#
end


#=
function save_clusters(glob::Params, clusters::Vector{Cluster})
return [deepcopy(c.rows) for c in clusters]
end
=#

function save_clusters(glob::Params, clusters::Vector{Cluster})
	return (
		nclusters = length(clusters),
		rowcluster = copy(glob.rowcluster),
		pos    = copy(glob.pos),
		rcomp  = copy(glob.rcomp)
		)
end

function restore_clusters!(glob::Params, clusters::Vector{Cluster}, saved)
	nclusters = saved.nclusters
	copyto!(glob.pos, saved.pos)
	copyto!(glob.rcomp, saved.rcomp)
	copyto!(glob.rowcluster, saved.rowcluster)
	if nclusters > length(clusters)
		while length(clusters) < nclusters
			newclust=setupNullCluster(glob)
			newclust.clustid=length(clusters)+1
			push!(clusters,newclust)
		end
	else
		while nclusters < length(clusters)
			pop!(clusters)
		end
	end
	for n in 1:nclusters
		nrows = 0
		for j in 1:glob.nrows
			go = glob.rowcluster[j] == n
			clusters[n].rows[j] = go
			if go				
				nrows +=1
			end
		end
		clusters[n].clustid = n
		clusters[n].nrows = nrows
	end
	updateClusterParams_full_one!(clusters, glob)
end


## optimizeClusters_EM outline

## Latent variables Z_i with values 1..K, indicating cluster
## assignment of i. 

## In GMM, P(X_i = x) = \sum_k π_k P(X_i=x|Z_i=k)

## where π_k ≡ P(Z_i=k)
## note, π_k doesn't depend on i, but the posterior
## P(Z_i=k|X_i) ≡ γ_{Z_i} (k) =  P(x|C_k)π_k/Σ()
## does depend on i. 

## Maintain a vector π_{ik} giving probability of membership for each
## sequence in each cluster, initially uniform

## 1. Recalculate π using the current clustering
## 2. Assign each sequence to its best cluster using π
## Iterate until no reassignments.

## Randomly initialize split (or initialize from previous split)
## this function receives the random split


## thought: instead of assigning each row to its best cluster at each step,
## generate an ensemble of possible clusters. Pick one of those based
## on its clusterLikelihood, but pick from the likelihood distribution,
## not the max likelihood; with a fictitious temperature β that is increased
## slowly (simulated annealing). 

function optimizeClusters_EM_shift!(glob::Params,clusters::Vector{Cluster},check::Int64)
	# sanity check on clusters
	nc = length(clusters)
	for c = 1:nc
		if clusters[c].clustid != c
			error("optimizeClusters_EM ERROR cluster IDs don't match: cluster ",c," has id ",clusters[c].clustid,"\n")
		end
		for n in 1:glob.nrows
			if clusters[c].rows[n] && glob.rowcluster[n] != c
				error("optimizeClustes_EM ERROR row ",n,"'s row index doesn't match its cluster ",c,"\n")
			end
		end
	end
	reassigned = true
	# nrows shoudl be total number of rows
	# nrows = sum([c.nrows for c in clusters])
	nrows = glob.nrows
	# π[i][j] = posterior prob. that i'th seq is in j'th cluster
	# initially uniform
	#=
	π = 1.0/nc .+ zeros(Float64,nc,nrows)
	π1 = 1.0/nc .+ zeros(Float64,nc,nrows)  
	=#

	logπ = fill(-log(nc), nc, nrows)
	logπ1 = similar(logπ)

	newindex = zeros(Int, nrows, nc)
	newflag = falses(nrows, nc)
	newlength = zeros(Int, nrows, nc)
	index = 0 
	val = 0.0
	shift = ceil(Int, glob.wlength/2)
	flag = true
	sum1 = 0
	sum2 = 0
	sum1_prev = 0
	sum2_prev = 0
	run = 0
	count1 = 0
	count2 = 0
	wlength = glob.wlength
	splice = false
	maxscore = -Inf
	maxc = 1
	logps = [Matrix{Float64}(undef, 4, glob.wlength) for _ in 1:nc]
	logp_free = Matrix{Float64}(undef, 4, glob.wlength)
	bestcluster = Vector{Int}(undef, nrows)
	#=
	num = -1
	if length(clusters) == 2
	num = 0
	end
	=#
	while reassigned
		#π1 .= 1.0/nc
		for c2 in 1:nc
			counts = clusters[c2].counts
			logp = logps[c2]
			D = log(clusters[c2].nrows + 4*glob.c)
			@inbounds for i in 1:glob.wlength
				for j in 1:4
					logp[j,i] = log(counts[j,i] + glob.c) - D
				end
			end
		end
		for n = 1:nrows
			maxscore = -Inf
			maxc = 1
			cl_num = glob.rowcluster[n]		      
			for c2 = 1:nc		
				if cl_num == c2
					splice = true
					logp = logp_free
				else
					splice = false
					logp = logps[c2]
				end
				temp, flag, index = rowLikelihood_shift(n,1-shift,glob.seqlen[n]-shift+1,clusters[c2],glob,logp,splice)
				#π1[c2,n] = log(π[c2,n]) + temp
				logπ1[c2,n] = logπ[c2,n] + temp
				score = logπ1[c2,n]
				newindex[n,c2] = index
				newflag[n,c2] = flag   
				if maxscore < score
					maxscore = score
					maxc = c2
				end
			end           		                
			@inbounds for c in 1:nc
				logπ1[c,n] -= maxscore
			end
			bestcluster[n] = maxc

		end
		# was in log space, now exponentiate and normalize
		#=
		for n = 1:nrows
		maxπ1 = maximum(@view π1[:,n])
		for np = 1:nc
		π1[np,n] = exp(π1[np,n]-maxπ1)
		end
		#π1[n] = exp.(π1[n].-maxπ1) # allocs, avoid
		# is there a faster way to do this without allocation?
		πs = 0.0
		for x = 1:nc
		πs += π1[x,n]
		end
		for x = 1:nc
		π1[x,n] /= πs
		end
		end
		=#
		#=
		for n in 1:nrows
		#m = maximum(@view logπ1[:,n])
		for c in 1:nc
		logπ1[c,n] -= maxscore
		end
		end
		=#
		# assign each sequence to its most probable cluster
		reassigned = false
		sum1_prev = sum1
		sum2_prev = sum2
		sum1 = 0
		sum2 = 0
		for n = 1:glob.nrows
			oldpos = glob.pos[n]
			oldflag = glob.rcomp[n]
			c_old = glob.rowcluster[n]
			#=
			list = @view π1[:,n]
			c_new = argmax(list)
			pmax = list[c_new]	
			=#
			#list = @view logπ1[:,n]
			c_new = bestcluster[n] #argmax(list)
			#pmax = list[c_new]
			if logπ1[c_old,n] < logπ1[c_new,n] #&& num < run
				# pick random if more than one
				#shuffle!(newc)
				#c_new = newc[1]
				spliceCluster!(clusters[c_old],n,glob)
				glob.pos[n]=newindex[n,c_new]
				glob.rcomp[n]=newflag[n,c_new]
				pushCluster!(clusters[c_new],n,glob)
				reassigned = true
				sum1 +=1	
			elseif oldpos!=newindex[n,c_old] || oldflag!=newflag[n,c_old]               
				#updateClusterParams!(clusters[c_old], glob, n, true)
				glob.pos[n]=newindex[n,c_old]
				glob.rcomp[n]=newflag[n,c_old]
				#updateClusterParams!(clusters[c_old], glob, n, false)
				reassigned = true
				sum2 +=1
			end
		end
		if 0<sum2
			updateClusterParams_full_one!(clusters,glob)
		end
		if sum1 == sum1_prev
			#println("sum1: ", sum1)
			count1+=1
		else
			count1=0
		end

		if sum2 == sum2_prev && 0 < sum2
			#println("sum2: ", sum2)
			count2+=1
		else
			count2=0
		end

		if count1 >= 10 || count2 >= 10
			println("EM appears stuck. Forcing termination.")
			reassigned = false
		end
		# avoid reallocating
		#π .= π1
		logπ .= logπ1
		#=
		println("EM iteration: sizes=", [c.nrows for c in clusters],
		" sum1=", sum1,
		" sum2=", sum2)
		=#
		#run +=1
	end
end


function get_bic(glob::Params,ll::Float64,clusters::Vector{Cluster})
	nparams = 0
	for c in glob.typevec
		nparams += c-1
	end
	nparams += 2*glob.lrow_n
	nparams *= length(clusters)
	# scikit-learn's nparams is adjusted by nclusters-1 : why? But try it
	nparams += length(clusters)-1
	return -2*ll +nparams*log(glob.nrows)
end

function getNclusters!(clusters::Vector{Cluster},glob::Params)
	# assume only one cluster in cluster, split it randomly
	for n = 1:glob.nclust-1
		newclust = setupNullCluster(glob)
		newclust.clustid = length(clusters)+1
		for m = 1:glob.nrows ÷ glob.nclust
			r = rand(1:glob.nrows)
			while clusters[1].rows[r]==false
				r = rand(1:glob.nrows)
			end
			spliceCluster!(clusters[1],r,glob)
			pushCluster!(newclust,r,glob)
		end
		println(newclust.nrows)
		push!(clusters,newclust)
	end
end

function addNewCluster!(clusters::Vector{Cluster},glob::Params,list::Vector{Int},check::Int64)
	# add a new cluster from worst sequences of other clusters, prior to EM
	newclust = setupNullCluster(glob)
	newclust.clustid = length(clusters)+1
	fact = 1
	logp = Matrix{Float64}(undef, 4, glob.wlength)
	# find 1/(N+1) worst sequences in existing clusters
	seqscorelist = Tuple{Float64,Int64}[]
	if check==1
		fact = length(list)+1
		for n in 1:glob.nrows
			c = glob.rowcluster[n]
			if length(clusters) < c
				println(c, " ", length(clusters))
				println(glob.rowcluster)
				error("addNewCluster: rowcluster error")
			end
			if c in list
				#spliceCluster!(clusters[c],n,glob)
				push!(seqscorelist,(rowLikelihood_one(n,clusters[c],glob,logp,true),n))
				#pushCluster!(clusters[c],n,glob)
			end
		end
	else
		fact = newclust.clustid
		for n in 1:glob.nrows
			c = glob.rowcluster[n]
			if length(clusters) < c
				println(c, " ", length(clusters))
				println(glob.rowcluster)
				error("addNewCluster: rowcluster error")
			end
			#spliceCluster!(clusters[c],n,glob)
			push!(seqscorelist,(rowLikelihood_one(n,clusters[c],glob,logp,true),n))
			#pushCluster!(clusters[c],n,glob)
		end
	end
	nbadids = convert(Int64,round(length(seqscorelist)/fact*0.9))
	sort!(seqscorelist, by = x -> x[1])
	badids = [n for (c,n) in seqscorelist[1:nbadids]]
	for n in badids
		spliceCluster!(clusters[glob.rowcluster[n]],n,glob)
		pushCluster!(newclust,n,glob)
	end
	push!(clusters,newclust)
end

function find_ids!(clusters::Vector{Cluster}, glob::Params)
	L = length(clusters)
	scores = zeros(Float64, L)
	logp = Matrix{Float64}(undef, 4, glob.wlength)
	for n in 1:glob.nrows
		id = glob.rowcluster[n]
		scores[id] += rowLikelihood_one(n, clusters[id], glob, logp, true)
	end
	for id in 1:L
		if clusters[id].nrows > 1
			scores[id] /= clusters[id].nrows
		end
	end
	indices2 = [id for id in 1:L if clusters[id].nrows > 1]
	sort!(indices2, by = id -> scores[id])	
	indices1 = collect(1:L)
	sort!(indices1, by = id -> clusters[id].nrows, rev = true)
	return indices1, indices2
end


function two_split!(clusters::Vector{Cluster}, idx::Int, glob::Params)
	if clusters[idx].nrows==1
		println("Cluster $idx not split")
		return
	end
	logp = Matrix{Float64}(undef, 4, glob.wlength)
	newclust=setupNullCluster(glob)
	newclust.clustid=length(clusters)+1
	newid=newclust.clustid
	seqscorelist=Tuple{Float64,Int64}[]
	for n in 1:glob.nrows
		c=glob.rowcluster[n]
		if c==idx             
			push!(seqscorelist,(rowLikelihood_one(n,clusters[c],glob,logp,true),n))               
		end
	end
	nbadids = convert(Int64,round(length(seqscorelist)/newclust.clustid*0.9))
	if nbadids == 0
		println("Cluster $idx not split")
		return
	end
	sort!(seqscorelist, by = x -> x[1])
	badids = [n for (c,n) in seqscorelist[1:nbadids]]
	for n in badids
		spliceCluster!(clusters[glob.rowcluster[n]],n,glob)
		pushCluster!(newclust,n,glob)
	end    	
	push!(clusters,newclust)
end

function clean!(clusters::Vector{Cluster},glob::Params)
	indicesE=Int64[]
	newindex=Int64[]
	indicesNE=Int64[]
	j=1
	for i in 1:length(clusters)
		if clusters[i].nrows==0
			push!(indicesE,i)
		else
			push!(indicesNE,i)
			push!(newindex,j)
			j=j+1
		end
	end
	d = Dict(zip(indicesNE, newindex))
	for i in reverse(indicesE)
		deleteat!(clusters, i)
	end
	for i in 1:length(clusters)
		clusters[i].clustid=i
	end
	for i in 1:glob.nrows
		if glob.rowcluster[i] in indicesNE
			id=glob.rowcluster[i]
			glob.rowcluster[i]=d[id]
		end
	end
end

function iterate_EM_BIC!(cl0::Cluster,glob::Params)
	llr = clusterLikelihood(glob,cl0)
	bic = get_bic(glob, llr, [cl0])
	if glob.debug
		println("iterate_EM_BIC: #clust=", 1, " llr=",llr," bic=",bic)
	end
	llr_best = llr
	bic_best = bic
	bic_last = 10000000000.0
	id_best = save_clusters(glob,[cl0])
	llr_last = llr
	clusters = [cl0]
	m=0
	N=0
	nold=length(clusters)
	check=0
	L=0
	while ((glob.nclust==0&&nold!=N)|| (glob.nclust > 0 && length(clusters) < glob.nclust))
		if glob.debug
			println("iterate_EM_BIC: #clust=", length(clusters), " llr=",llr," bic=",bic)
		end
		bic_last = bic
		llr_last = llr
		nold=length(clusters)
		n=nold+m
		for i in 1:n
			two_split!(clusters,i,glob)
		end

		optimizeClusters_EM!(glob,clusters)
		llr = sum([clusterLikelihood(glob,c) for c in clusters])
		bic = get_bic(glob, llr, clusters)
		if glob.debug
			println("iterate_EM_BIC: aftersplit #clust=", length(clusters), " llr=",llr," bic=",bic)
		end
		if (any(map(x->x.nrows==0,clusters)))
			clean!(clusters,glob)
		end
		nnew=length(clusters)
		println(length(clusters))
		if (bic > bic_last  && glob.nclust==0) || any(map(x->x.nrows==0,clusters))
			L=length(clusters)
			restore_clusters!(glob,clusters,id_best)
			N=div(nold+nnew,2)
			m=N-2*nold
			check=1
		else
			if(check==1)
				id_best=save_clusters(glob,clusters)
				N=div(nnew+L,2)
				m=N-2*nnew
			else
				id_best=save_clusters(glob,clusters)
			end
		end
		if (nold==N)
			println("Terminate")
			return clusters
		end
	end
	return clusters
end




# find the average <P(D|C)^{β-1}> required for ML calculation

function find_Z(glob::Params, clusters::Vector{Cluster})
	# find average of P(D|C)^{β-1}
	ll_list = Float64[]
	ll_best = -10000000000.0
	clusterids = save_clusters(glob,clusters)
	nrows = glob.nrows
	Niter1 = glob.niter
	Niter = Niter1 * nrows
	nsnap = Niter ÷ 1000
	if nsnap==0
		nsnap = 1
	end
	nC = length(clusters)

	#scores = Float64[0.0 for i in 1:nC]
	scores = zeros(Float64, nC)
	weights = zeros(Float64, nC)
	logp = Matrix{Float64}(undef, 4, glob.wlength)
	ll_running = sum([clusterLikelihood(glob,c) for c in clusters])

	for n = 1:Niter # equilibriation = 10%
		nr = rand(1:nrows)
		nclust = glob.rowcluster[nr]
		#spliceCluster!(clusters[nclust],nr,glob)
		cl_orig = nclust

		# Gibbs select over all clusters

		for nc1 in 1:nC
			if nclust == nc1
				scores[nc1] = rowLikelihood_one(nr,clusters[nc1],glob,logp,true)
			else
				scores[nc1] = rowLikelihood_one(nr,clusters[nc1],glob,logp,false)
			end
		end
		# select from exp(scores)
		newclust = pickFromScores(scores,glob.beta,weights)
		if nclust != newclust
			spliceCluster!(clusters[nclust],nr,glob)
			pushCluster!(clusters[newclust],nr,glob)
		end
		ll_running += scores[newclust]-scores[nclust]
		if mod(n,nsnap)==0 && n>Niter÷10 # equilibriation = 10%
			push!(ll_list, ll_running)
		end
	end
	restore_clusters!(glob,clusters,clusterids)
	lZ = avg_logliklist(ll_list*(glob.beta-1))
	return lZ
end


function sampleClusters_HM(glob::Params, clusters::Vector{Cluster})

	ll_list = Float64[]
	clusterids = save_clusters(glob,clusters)
	nrows = glob.nrows
	#counts = [Dict{Int64,Float64}() for c in clusters]
	counts = 0
	Niter1 = glob.niter
	Niter = Niter1 * nrows
	nsnap = Niter ÷ 1000
	if nsnap == 0
		nsnap = 1
	end

	nC = length(clusters)
	#scores = Float64[0.0 for i in 1:nC]
	#=
	for count in counts
	for n in 1:glob.nrows
	count[n] = 0.0
	end
	end
	=#
	ll_running = sum([clusterLikelihood(glob,c) for c in clusters])
	ll_best = ll_running
	if glob.debug
		println("sampleclustersHM 1 ", [(c.clustid, c.nrows) for c in clusters])
		println("ll_running= ",ll_running)
	end
	logp = Matrix{Float64}(undef, 4, glob.wlength)
	scores = zeros(Float64, nC)
	weights = zeros(Float64, nC)
	for n = 1:Niter # equilibriation = 10%
		nr = rand(1:nrows)
		nclust = glob.rowcluster[nr]
		# don't leave an empty cluster
		if clusters[nclust].nrows==1
			continue
		end
		#spliceCluster!(clusters[nclust],nr,glob)
		# Gibbs select over all clusters
		for nc1 in 1:nC
			if nc1 == nclust
				scores[nc1] = rowLikelihood_one(nr,clusters[nc1],glob,logp,true)
			else
				scores[nc1] = rowLikelihood_one(nr,clusters[nc1],glob,logp,false)
			end
		end
		# select from exp(scores)
		newclust = pickFromScores(scores,glob.beta,weights)
		if nclust != newclust
			spliceCluster!(clusters[nclust],nr,glob)
			pushCluster!(clusters[newclust],nr,glob)
		end
		ll_running += (scores[newclust]-scores[nclust])


		if mod(n,nsnap)==0 && n>Niter÷10 # equilibriation = 10%
			#=
			# FIXME if we even want counts...
			for r in 1:glob.nrows
			counts[glob.rowcluster[r]][r] += 1.0/Niter1
			end
			=#
			push!(ll_list, ll_running)
			if ll_running > ll_best
				ll_best = ll_running
				clusterids = save_clusters(glob,clusters)
			end
		end
	end

	if glob.debug
		println("sampleclustersHM 2 ", [(c.clustid, c.nrows) for c in clusters])
	end
	restore_clusters!(glob,clusters,clusterids)
	if glob.debug
		println("sampleclustersHM 3 ", [(c.clustid, c.nrows) for c in clusters])
	end
	lZ = find_Z(glob,clusters)
	ll_hm = -avg_logliklist(-ll_list*glob.beta) -lZ
	# ll_hm = -1/glob.beta * avg_logliklist(-ll_list*glob.beta)
	#ll_hm = -1/glob.beta * avg_logliklist(-ll_list*glob.beta) + 1/glob.beta*(1-glob.beta)*nrows*log(length(clusters))
	return counts, ll_hm, ll_best
end


# simpson's rule, assume x is equally spaced
function simpson(x::Vector{Float64},y::Vector{Float64})
	h = x[2]-x[1]
	n = convert(Int64,round((x[end]-x[1])/h))
	integ = y[1]+y[end]
	for i = 1:n÷2
		integ += 4*y[2*i]
	end
	for i = 1:(n÷2-1)
		integ += 2*y[2*i+1]
	end
	return h/3*integ
end


# thermodynamic integration:
# log ML = int_0^1 <log(P(D|C,θ)>_β dβ
# where <X>_β = \int X q_β(θ)/Z_β dθ
# and q_β(θ) = P(D|C,θ)^β P(θ|C) ≈ P(D|(C,θ)^β
# So, at a given β, sample from P(D|C,θ)^β and average log P(D|C,θ)
# Integrate over β using Simpson's rule

# in sampling, generally: try
# calc total cluster likelihood once at beginning
# update with -rowlikelihood(oldcluster)+rowlikelihood(newcluster)


function sampleClusters_TI(glob::Params, clusters::Vector{Cluster})

	clusterids = save_clusters(glob,clusters)
	integrand = Float64[]
	betalist = Float64[]
	nrows = glob.nrows

	for beta = 0.0:0.1:1.0
		ll_list = Float64[]

		Niter1 = glob.niter
		Niter = Niter1 * nrows
		nsnap = Niter ÷ 1000
		if nsnap==0
			nsnap = 1
		end
		nC = length(clusters)
		scores = Float64[0.0 for i in 1:nC]
		ll_running = sum([clusterLikelihood(glob,c) for c in clusters])
		#count=0;inc=1/Niter;
		for n = 1:Niter # equilibriation = 10%
			nr = rand(1:nrows)
			nclust = glob.rowcluster[nr]
			# don't leave an empty cluster
			if clusters[nclust].nrows==1
				continue
			end
			spliceCluster!(clusters[nclust],nr,glob)
			cl = clusters[nclust]
			#= if cl.nrows != length([x for x in cl.rows if x])
			error("samplecluster_ti spliceCluster: nrows=",cl.nrows," but ", length([x for x in cl.rows if x])," true")
			end 
			=#
			# Gibbs select over all clusters
			for nc1 in 1:nC
				scores[nc1] = rowLikelihood(nr,clusters[nc1],glob)
			end
			# select from exp(scores)
			newclust = pickFromScores(scores*beta)
			pushCluster!(clusters[newclust],nr,glob)
			ll_running += (scores[newclust]-scores[nclust])
			#=
			cl = clusters[newclust]            
			if cl.nrows != length([x for x in cl.rows if x])
			error("samplecluster_ti pushCluster: nrows=",cl.nrows," but ", length([x for x in cl.rows if x])," true")
			end
			=#

			if mod(n,nsnap)==0 && n>Niter÷10 # equilibriation = 10%
				#if n > Niter÷10
				#ll = sum([clusterLikelihood(glob,c) for c in clusters])        
				push!(ll_list, ll_running)
			end
			#=
			count=count+1
			if mod(count,50000)==0
			println(count)
			end
			=#
		end
		#println("##")
		#ll = sum([clusterLikelihood(glob,c) for c in clusters])                
		#println(ll," ",ll_running)

		restore_clusters!(glob,clusters,clusterids)
		#ll = avg_logliklist(ll_list)
		ll = sum(ll_list)/length(ll_list)
		push!(betalist,beta)
		push!(integrand,ll)
	end
	# ll_hm = -1/glob.beta * avg_logliklist(-ll_list*glob.beta)
	#ll_hm = -1/glob.beta * avg_logliklist(-ll_list*glob.beta) + 1/glob.beta*(1-glob.beta)*nrows*log(length(clusters))
	return simpson(betalist,integrand)
end



# bisect_HM! called after an upper bound on number of possible clusters reached
# bisection routine is not exact due to empty clusters

function bisect_HM!(cl::Vector{Cluster},glob::Params,n::Int,score::Float64,Score::Float64,CHECK::Int)
	L=length(cl)+n
	if(n<=1)
		return cl,score,glob
	else
		N=div(n,2)
	end
	check=0;go=1;
	temp=save_clusters(glob,cl)
	Temp=save_clusters(glob,cl)
	Glob=deepcopy(glob)
	cl,ll_hm,nnew=routine_HM(cl,glob,N,CHECK,1)
	if ll_hm>=score && ll_hm<Score
		N=L-length(cl)
	else
		N=length(cl)-temp.nclusters
	end
	if 1<N
		while(go==1)
			println("N: ",N)
			N=div(N,2)
			if (ll_hm>=score && ll_hm<Score)
				println("BRANCH1")
				score=ll_hm
				temp=save_clusters(glob,cl)
				cl,ll_hm,nnew=routine_HM(cl,glob,N,CHECK,1)
				if ll_hm<=score
					println("length(cl)=$(length(cl)),length(temp)=$(temp.nclusters)")
					N=length(cl)-temp.nclusters
				else
					println("length(L)=$L,length(cl)=$(length(cl))")
					N=L-length(cl)
				end
			else
				println("BRANCH2")
				if (Score<=ll_hm)
					L=length(cl)
					check=1
					Score=ll_hm
					Temp=deepcopy(cl)
					Glob=deepcopy(glob)
				end
				if temp.nclusters<=length(cl)
					restore_clusters!(glob,cl,temp)
				else
					return cl,ll_hm,glob
				end
				cl,ll_hm,nnew=routine_HM(cl,glob,N,CHECK,1)
				if ll_hm<=score
					println("length(cl)=$(length(cl)),length(temp)=$(temp.nclusters)")
					N=length(cl)-temp.nclusters
				else
					println("length(L)=$L,length(cl)=$(length(cl))")
					N=L-length(cl)
				end
			end
			if N<=1
				println("ENTERED")
				go=0
			end
		end
		println("EXIT")
	else
		if ll_hm>score
			println("1")
			println(ll_hm)
			return cl,ll_hm,glob
		else
			println("2")
			println(score)
			restore_clusters!(glob,cl,temp)
			return cl,score,glob
		end
	end
	if(check==1)
		if ll_hm>score
			if Score>ll_hm
				return Temp,Score,Glob
			else
				return cl,ll_hm,glob
			end
		else
			if Score>score
				return Temp,Score,Glob
			else
				restore_clusters!(glob,cl,temp)
				return cl,score,glob
			end
		end
	else
		if ll_hm>score
			return cl,ll_hm,glob
		else
			restore_clusters!(glob,cl,temp)
			return cl,score,glob
		end

	end
end



# routine_HM is used to add arbitrary number of clusters
function routine_HM(cl::Vector{Cluster},glob::Params,n::Int,Go::Int,Check::Int)
	println("Number of clusters to be added: ", n)
	println("Starting length: ", length(cl))
	list=Int64[]
	if Check==0
		_,cluster_list=find_ids!(cl,glob)
		i=0
		for j in cluster_list
			i+=1
			if(i<n+1)                  
				two_split!(cl,j,glob)
			end			
		end
	elseif Check==1
		i=0
		println("find_ids! branch")
		_,cluster_list=find_ids!(cl,glob)
		for j in cluster_list
			i+=1
			if(i<n+1)                         
				two_split!(cl,j,glob)
			end
		end   
	elseif Check==2
		two_split!(cl,1,glob)
	else
		addNewCluster!(cl,glob,list,0)
	end
	if any(x -> x.nrows == 0, cl)
		clean!(cl,glob)
		println("Empty clusters present")
		println("Cluster length after cleaning: ", length(cl))
	end
	println("Cluster length after addition: ", length(cl))
	if Check==2
		optimizeClusters_EM_shift!(glob,cl,1)
	else
		optimizeClusters_EM_shift!(glob,cl,0)
	end
	println("EM check")
	if any(x -> x.nrows == 0, cl)
		clean!(cl,glob)
		println("Empty clusters present")
		println("Cluster length after cleaning: ", length(cl))
	end	
	nnew=length(cl)
	println("Final cluster length: ", nnew)
	llr = sum([clusterLikelihood(glob,c) for c in cl])
	id = save_clusters(glob,cl)
	counts,ll_hm,ll_best = sampleClusters_HM(glob,cl)
	restore_clusters!(glob,cl,id)
	if glob.debug
		println("iterate_EM_HM aftersample #clust=", length(cl), " llr=",llr," llbest=",ll_best," ll_hm=",ll_hm)
	end
	flush(stdout)
	return cl,ll_hm,nnew
end

# 1 and 0 are choices for cluster addition methods
# 1 is the percentile based method
function iterate_EM_HM!(cl0::Cluster,glob::Params)
	clusters,ll_hm=EM_HM!(cl0,glob,1)
	println("Terminating with #clust=",length(clusters),"ll_hm=",ll_hm)
	return clusters
end

# initialisation for reverse complement and motif start positions
function pick_start(glob::Params)
	rcomp=rand(Bool,glob.nrows)
	wlength=glob.wlength
	if wlength>=glob.min
		println("Motif length greater than sequence length.")
		return
	end
	pos = Int64[]
	shift = ceil(Int, wlength / 2)
	for i in 1:glob.nrows
		start=rand(1 : glob.seqlen[i] - wlength + 1)
		push!(pos,start)
	end
	return pos,rcomp
end

function EM_HM!(cl0::Cluster,glob::Params,Check::Int)
	rep=0
	runs=1
	cl_temp=deepcopy(cl0)
	glob_temp=deepcopy(glob)
	ll_hm_BEST=0.0
	glob_best=deepcopy(glob)
	cluster_best=deepcopy([cl0])
	reassign = true
	while rep<runs+1	
		if 0 < rep
			Cl1=deepcopy(cl_temp)
			println("Run $rep")
			glob_new=deepcopy(glob_temp)
			if reassign
				println("Random branch")
				glob_new.pos,glob_new.rcomp=pick_start(glob_new)
			else
				println("Reassign branch")
				glob_new.pos=deepcopy(glob_best.pos)
				glob_new.rcomp=deepcopy(glob_best.rcomp)
			end
			glob=glob_new
			updateClusterParams_full!(Cl1,glob)
			llr = clusterLikelihood(glob,Cl1)
		else
			llr = clusterLikelihood(glob,cl0)
		end
		ll_hm = llr
		reassign = true
		if glob.debug
			println("iterate_EM_HM #clust=", 1, " llr=",llr," ll_hm=",ll_hm)
		end
		ll_hm_best = ll_hm
		ll_hm_last = -10000000000.0
		ll_hm_prev = -10000000000.0
		ll_hm_Prev = -10000000000.0
		ll_hm_PREV = -10000000000.0
		score_best = -10000000000.0
		if 0 < rep
			id_initial = save_clusters(glob, [Cl1])
			id_best = id_initial
			id_prev = id_initial
			id_last = id_initial
			id_Last = id_initial
			clusters = [Cl1];
		else
			id_initial = save_clusters(glob, [cl0])
			id_best = id_initial
			id_prev = id_initial
			id_last = id_initial
			id_Last = id_initial
			clusters = [cl0];
		end
		llr_last = llr
		a=0.0;b=0.0
		pos=glob.pos
		wlength=glob.wlength
		println("Window length is: ",wlength)
		enter = false; exit = false
		flag=0
		n=1;check=3;Check=0;nnew=length(clusters);length_prev=length(clusters)
		Diff=0.0;Diff_last=0.0;Diff_Last=0.0
		go=0;run=1;CHECK=0;stop=0;Go=1;score=0;Score=0;count=0;
		clust_low = -1000; clust_high = 1000
		while (go==0||go==1)
			if glob.debug
				println("iterate_EM_HM #clust=", length(clusters), " llr=",llr," ll_hm=",ll_hm)
			end

			if CHECK==3 && check==3
				restore_clusters!(glob,clusters,id_best)
				check=2
				stop=0
			else
				ll_hm_PREV=ll_hm_Prev
				ll_hm_Prev=ll_hm_prev		
				ll_hm_prev=ll_hm_last
				ll_hm_last=ll_hm
				length_Prev=length_prev
				length_prev=nnew
			end	
			stop=0
			if run==1
				clusters,ll_hm,nnew=routine_HM(clusters,glob,n,1,2)
				score_best=ll_hm
			else
				clusters,ll_hm,nnew=routine_HM(clusters,glob,n,0,CHECK)	
			end
			if ( length_prev == nnew && run == 1 )  # restart until at least one non empty cluster is added
				glob.pos,glob.rcomp = pick_start(glob)
				updateClusterParams_full!(clusters[1],glob)
				println("Shuffling motif start positions.")
				stop=1
			end
			if ( (0<n || go==1) && stop == 0)
				#println("ll_hm_prev=$ll_hm_prev,ll_hm_last=$ll_hm_last,ll_hm=$ll_hm")
				diff1=(ll_hm_last-ll_hm_prev)/abs(ll_hm_prev)*100;#println(diff1)
				diff2=(ll_hm-ll_hm_last)/abs(ll_hm_last)*100;#println(diff2)
				if diff1<diff2
					Diff=((diff2-diff1)/diff2)*100;#println(Diff_last)
					if Diff<=Diff_last && go==1 && Check==0
						CHECK=3
						stop=1
						Check=1
						Go=0 
						score_best = ll_hm
						clust_low=length(clusters);println("clust_low is: ",clust_low)
						clust_high=2*length(clusters);println("clust_high is: ",clust_high)
					end
					Diff_Last=Diff_last
					Diff_last=Diff;#println(Diff_last)
				else
					Diff=((diff1-diff2)/diff1)*100;#println(Diff_last)
					if Diff<=Diff_last && go==1 && Check==0
						CHECK=3
						stop=1
						Check=1
						Go=0              
						score_best = ll_hm
						clust_low=length(clusters);println("clust_low is: ",clust_low)
						clust_high=2*length(clusters);println("clust_high is: ",clust_high)
					end
					Diff_Last=Diff_last
					Diff_last=Diff;#println(Diff_last)
				end	
				go=1
			end
			println("length_prev=$(length_prev),nnew=$(nnew)")
			if (stop == 0 && nnew == length_prev)
				check=1
				if ll_hm_last < ll_hm
					id_best = save_clusters(glob,clusters)
					ll_hm_last = ll_hm
				end
			end
			#=
			if Go ==0 && score_best < ll_hm && nnew < clust_low
			Go = 2
			end
			if rep == 1 && score_best < ll_hm && nnew < clust_low
			Go=3
			end
			=#
			if((ll_hm <= ll_hm_last || check < 2  || clust_high <= nnew ) && stop == 0)  # extended bisection routine
				println("ENTERED")
				# finds highest scoring  models between n, n-1 and n-1, n-2
				# stop conditions decide branch
				if(check==1)
					println("length of id_Last=",id_Last.nclusters,"length of id_last=",
						id_last.nclusters,"length of id_prev=",id_prev.nclusters,"length of id_best=",id_best.nclusters)
					n1=id_prev.nclusters-id_last.nclusters
					n2=id_best.nclusters-id_prev.nclusters
					restore_clusters!(glob,clusters,id_prev)
					cl2,ll_hm2,glob=bisect_HM!(clusters,glob,n2,ll_hm_prev,ll_hm_last,Check)
					L2=length(cl2)
					id=save_clusters(glob,cl2)
					restore_clusters!(glob,cl2,id_last)
					println("Starting length=",length(cl2))
					cl1,ll_hm1,glob=bisect_HM!(cl2,glob,n1,ll_hm_Prev,ll_hm_prev,Check)
					L1=length(cl1)
					if(ll_hm_last>ll_hm2)
						id=id_best
						L2=id_best.nclusters
						ll_hm2=ll_hm_last
					end
					if(ll_hm_prev>ll_hm1)
						L1=id_prev.nclusters
						restore_clusters!(glob,cl1,id_prev)
						ll_hm1=ll_hm_prev
					end

				else
					println("length of id_last=",id_last.nclusters,"length of id_prev=",
						id_prev.nclusters,"length of id_best=",id_best.nclusters,"length of id_current=",length(clusters))	
					n1=id_best.nclusters-id_prev.nclusters
					n2=length(clusters)-id_best.nclusters
					ID=save_clusters(glob,clusters)
					restore_clusters!(glob,clusters,id_best)
					cl2,ll_hm2,glob=bisect_HM!(clusters,glob,n2,ll_hm_last,ll_hm,Check)
					L2=length(cl2)
					id=save_clusters(glob,cl2)
					restore_clusters!(glob,cl2,id_prev)
					println("Starting length=",length(cl2))
					cl1,ll_hm1,glob=bisect_HM!(cl2,glob,n1,ll_hm_prev,ll_hm_last,Check)
					L1=length(cl1)
					if(ll_hm>ll_hm2)
						L2=ID.nclusters
						id=ID
						ll_hm2=ll_hm
					end
					if(ll_hm_last>ll_hm1)
						L1=id_best.nclusters
						restore_clusters!(glob,cl1,id_best)
						ll_hm1=ll_hm_last
					end
				end
				println("(id_prev,id_best)=",L1,",",ll_hm1)
				println("(id_best,id_current)=",L2,",",ll_hm2)
				Id=save_clusters(glob,cl1)
				final,ll_hm,glob=bisect_HM!(cl1,glob,L2-L1,ll_hm1,ll_hm2,Check)  # bisect betweeen the best models obtained previously
				if(ll_hm1<ll_hm2)
					flag=1
					score=ll_hm2
				else
					score=ll_hm1
				end
				if(ll_hm<score)
					if flag==0
						restore_clusters!(glob,final,Id)
						temp=final
					else
						restore_clusters!(glob,final,id)
						temp=final
					end

				else
					temp=final
					score=ll_hm
				end

				if rep == 0 && clust_low <= length(temp)
					println("Terminating with #clust=",length(temp)," ll_hm=",score)
					return temp, score
				end

				if rep == 0
					ll_hm_BEST=score
					cluster_best=deepcopy(temp)
					glob_best=deepcopy(glob)                                
				else
					if ll_hm_BEST<score	                                
						ll_hm_BEST=score
						cluster_best=deepcopy(temp)
						glob_best=deepcopy(glob)
						reassign = false
					end
					if rep == runs
						glob.pos = glob_best.pos
						glob.rcomp = glob_best.rcomp
						glob.rowcluster = glob_best.rowcluster
						for c in cluster_best
							updateClusterParams_full!(c, glob)
						end
						println("Terminating with #clust=",length(cluster_best)," ll_hm=",ll_hm_BEST)
						return cluster_best, ll_hm_BEST
					end
				end

				#=
				if(check == 1)  # bisect between the highest scoring model so far and the earliest available model
				id=save_clusters(glob,temp)
				restore_clusters!(glob,temp,id_Last)
				Final,Score,glob=bisect_HM!(temp,glob,length(id.rows)-length(temp),ll_hm_PREV,score,Check)
				else
				id=save_clusters(glob,temp)
				restore_clusters!(glob,temp,id_last)
				Final,Score,glob=bisect_HM!(temp,glob,length(id.rows)-length(temp),ll_hm_Prev,score,Check)
				end
				if(score <= Score)
				if rep<0
				println("RESTARTING with #clust=",length(Final),"ll_hm=",Score)
				println(glob.pos)
				else
				println("Terminating with #clust=",length(Final),"ll_hm=",Score)
				return Final,Score
				end
				else
				if rep<0
				println("RESTARTING with #clust=",length(id.rows),"ll_hm=",score)
				restore_clusters!(glob,Final,id)
				println(glob.pos)
				else
				println("Terminating with #clust=",length(id.rows),"ll_hm=",score)
				restore_clusters!(glob,Final,id)
				return Final,score
				end
				end
				=#
				go=2
			else
				n = nnew
				if stop == 0
					run+=1
				end
				# routine to preserve earlier clusters
				if stop == 0
					#=
					id = save_clusters(glob,clusters)
					restore_clusters!(glob,clusters,id_last)
					id_Last = save_clusters(glob,clusters)
					restore_clusters!(glob,clusters,id_prev)
					id_last = save_clusters(glob,clusters)
					id_prev = id_best
					restore_clusters!(glob,clusters,id)
					id_best = save_clusters(glob,clusters)
					=#
					id_Last = id_last
					id_last = id_prev
					id_prev = id_best
					id_best = save_clusters(glob, clusters)
				end
			end
		end
		rep+=1
	end
end

function bisect_TI!(cl::Vector{Cluster},glob::Params,n::Int,score::Float64,CHECK::Int)
	count=0
	if(n==1)
		N=1
		count=1
	elseif(n==0)
		return cl,score
	else
		N=div(n,2)
		if N==1
			count=1
		end
	end
	check=0
	temp=save_clusters(glob,cl)
	cl,ll_ti,nnew=routine_TI(cl,glob,N,CHECK,1)
	while(count<3)
		if(N>1)
			N=div(N,2)
		else
			count=count+1
			println("count=",count)
		end
		if(ll_ti>=score)
			check=0
			score=ll_ti
			temp=save_clusters(glob,cl)
			if(count<=1)
				cl,ll_ti,nnew=routine_TI(cl,glob,N,CHECK,1)
			end
		else
			check=1
			if(length(temp.rows)<=length(cl))
				restore_clusters!(glob,cl,temp)
			else
				return cl,ll_ti
			end
			if(count<=1)
				cl,ll_ti,nnew=routine_TI(cl,glob,N,CHECK,1)
			end
		end
	end
	if(check==1)
		ll_ti=score
	end
	return cl,ll_ti
end



# routine_TI is used to add arbitrary number of clusters
function routine_TI(cl::Vector{Cluster},glob::Params,n::Int,Go::Int,Check::Int)
	println("Cluster length=",length(cl))
	println("Number of clusters to be added: ", n)
	for i in 1:n
		addNewCluster!(cl,glob,Go)
		if(Go==0)
			optimizeClusters_EM_one_shift!(glob,cl)
			if (any(map(x->x.nrows==0,cl)))
				clean!(cl,glob)
			end
		end
	end
	println("Cluster length after addition: ", length(cl))
	optimizeClusters_EM_shift!(glob,cl)
	println("EM check")
	if (any(map(x->x.nrows==0,cl)))  
		clean!(cl,glob)
		println("Empty clusters present")
		println("Cluster length after cleaning: ", length(cl))
	end
	nnew=length(cl)
	println("Final cluster length: ", length(cl))
	llr = sum([clusterLikelihood(glob,c) for c in cl])
	id = save_clusters(glob,cl)
	ll_ti = sampleClusters_TI(glob,cl)
	restore_clusters!(glob,cl,id)
	if glob.debug
		println("iterate_EM_TI aftersample #clust=", length(cl), " llr=",llr," ll_ti=",ll_ti)
	end
	flush(stdout)
	return cl,ll_ti,nnew
end

# fixed_TI is used to add clusters one at a time
function fixed_TI(cl::Vector{Cluster},glob::Params,n::Int,score::Float64,GO::Int)
	score_last=score-1.0
	temp=cl
	go=1
	while(score_last<score && go==1)
		score_last=score
		temp=save_clusters(glob,cl)
		cl,score,_=routine_TI(cl,glob,1,1)
	end
	restore_clusters!(glob,cl,temp)
	return cl,score_last
end

# 1 and 0 are choices for cluster addition methods
# 1 is the percentile based method
function iterate_EM_TI!(cl0::Cluster,glob::Params)
	clusters,ll_ti=EM_TI!(cl0,glob,1)
	println(glob.pos)
	println("Terminating with #clust=",length(clusters),"ll_ti=",ll_ti)
	return clusters
end


function EM_TI!(cl0::Cluster,glob::Params,Check::Int)
	llr = clusterLikelihood(glob,cl0)
	ll_ti = llr
	if glob.debug
		println("iterate_EM_TI #clust=", 1, " llr=",llr," ll_ti=",ll_ti)
	end
	ll_ti_best = ll_ti
	ll_ti_last = -10000000000.0
	ll_ti_prev = -10000000000.0
	ll_ti_Prev = -10000000000.0
	ll_ti_PREV = -10000000000.0

	id_best = save_clusters(glob,[cl0])
	id_prev = save_clusters(glob,[cl0])
	id_last = save_clusters(glob,[cl0])
	id_Last = save_clusters(glob,[cl0])
	llr_last = llr
	clusters = [cl0];
	n=1;check=0;nnew=length(clusters);length_prev=length(clusters)
	diff_last=0;diff=0;fact=0.0;go=0;run=1;stop=0
	pos=glob.pos
	wlength=glob.wlength
	flag=0
	while (go==0||go==1)
		if glob.debug
			println("iterate_EM_TI #clust=", length(clusters), " llr=",llr," ll_ti=",ll_ti)
		end
		ll_ti_PREV=ll_ti_Prev
		ll_ti_Prev=ll_ti_prev
		ll_ti_prev=ll_ti_last
		ll_ti_last=ll_ti
		length_Prev=length_prev
		length_prev=nnew
		clusters,ll_ti,nnew=routine_TI(clusters,glob,n,Check,1)
		stop=0
		if (length_prev==nnew && go==0)  # restart until at least one non empty cluster is added
			glob.pos,_ = pick_start(glob,wlength)
			println("Shuffling motif start positions.")
			stop=1
		end
		if ((n>4 || go==1) && stop==0)  # calculate the rate of change of ll_ti score
			L2=2^run-2^(run-1)
			L1=2^(run-1)-2^(run-2)
			diff_last=(ll_ti_last-ll_ti_prev)/L1;println(diff_last)
			diff=(ll_ti-ll_ti_last)/L2;println(diff)
		end
		if ((diff<=diff_last && 4<n || diff<=diff_last && go==1) && stop==0)  # calculate the percentage of clusters to be added
			go=1
			fact=1.0-((diff_last-diff)/diff_last)
		end
		if ((length_prev==nnew|| length(clusters)<length(id_best.rows) || length(clusters)<=length(id_best.rows)+2 && ll_ti<=ll_ti_last) && stop==0)  # heuristic stop conditions
			check=1
			if ll_ti>ll_ti_last
				id_best=save_clusters(glob,clusters)
				ll_ti_last=ll_ti
			end

		elseif diff<0.2 && go==1 && stop==0
			check=2
		end
		if( (ll_ti<=ll_ti_last||check==1||check==2) && stop==0)  # extended bisection routine
			println("ENTERED")
			# finds highest scoring  models between n, n-1 and n-1, n-2
			# stop conditions decide branch
			if(check==1)
				println("length of id_Last=",length(id_Last.rows),"length of id_last=",length(id_last.rows),"length of id_prev=",length(id_prev.rows),"length of id_best=",length(id_best.rows))
				n1=length(id_prev.rows)-length(id_last.rows)
				n2=length(id_best.rows)-length(id_prev.rows)
				restore_clusters!(glob,clusters,id_prev)
				cl2,ll_ti2=bisect_TI!(clusters,glob,n2,ll_ti_prev,Check)
				L2=length(cl2)
				id=save_clusters(glob,cl2)
				restore_clusters!(glob,cl2,id_last)
				println("Starting length=",length(cl2))
				cl1,ll_ti1=bisect_TI!(cl2,glob,n1,ll_ti_Prev,Check)
				L1=length(cl1)
				if(ll_ti_last>ll_ti2)
					id=id_best
					L2=length(id_best.rows)
					ll_ti2=ll_ti_last
				end
				if(ll_ti_prev>ll_ti1)
					L1=length(id_prev.rows)
					restore_clusters!(glob,cl1,id_prev)
					ll_ti1=ll_ti_prev
				end

			else
				println("length of id_last=",length(id_last.rows),"length of id_prev=",length(id_prev.rows),"length of id_best=",length(id_best.rows),"length of id_current=",length(clusters))	
				n1=length(id_best.rows)-length(id_prev.rows)
				n2=length(clusters)-length(id_best.rows)
				ID=save_clusters(glob,clusters)
				restore_clusters!(glob,clusters,id_best)
				cl2,ll_ti2=bisect_TI!(clusters,glob,n2,ll_ti_last,Check)
				L2=length(cl2)
				id=save_clusters(glob,cl2)
				restore_clusters!(glob,cl2,id_prev)
				println("Starting length=",length(cl2))
				cl1,ll_ti1=bisect_TI!(cl2,glob,n1,ll_ti_prev,Check)
				L1=length(cl1)
				if(ll_ti>ll_ti2)
					L2=length(ID.rows)
					id=ID
					ll_ti2=ll_ti
				end
				if(ll_ti_last>ll_ti1)
					L1=length(id_best.rows)
					restore_clusters!(glob,cl1,id_best)
					ll_ti1=ll_ti_last
				end
			end
			println("(id_prev,id_best)=",L1,",",ll_ti1)
			println("(id_best,id_current)=",L2,",",ll_ti2)
			Id=save_clusters(glob,cl1)
			final,ll_ti=bisect_TI!(cl1,glob,L2-L1,ll_ti1,Check)  # bisect betweeen the best models obtained previously
			#final,ll_ti=fixed_TI(cl1,glob,1,ll_ti1,Check)
			if(ll_ti1<ll_ti2)
				flag=1
				score=ll_ti2
			else
				score=ll_ti1
			end
			if(ll_ti<score)
				if flag==0
					restore_clusters!(glob,final,Id)
					temp=final
				else
					restore_clusters!(glob,final,id)
					temp=final
				end

			else
				temp=final
				score=ll_ti
			end
			if(check==1)  # bisect between the highest scoring model so far and the earliest available model
				id=save_clusters(glob,temp)
				restore_clusters!(glob,temp,id_Last)
				Final,Score=bisect_TI!(temp,glob,length(id.rows)-length(temp),ll_ti_PREV,Check)
				#        Final,Score=fixed_TI(temp,glob_final,1,ll_ti_Prev,1)
			else
				id=save_clusters(glob,temp)
				restore_clusters!(glob,temp,id_last)
				Final,Score=bisect_TI!(temp,glob,length(id.rows)-length(temp),ll_ti_Prev,Check)
				#	Final,Score=fixed_TI(temp,glob_final,1,ll_ti_Prev,1)
			end
			if(score<=Score)
				println("Terminating with #clust=",length(Final),"ll_ti=",Score)
				return Final,Score			
			else
				println("Terminating with #clust=",length(id.rows),"ll_ti=",score)
				restore_clusters!(glob,Final,id)
				return Final,score			
			end

		else
			n=nnew
			run=run+1
			# instead of doubling, add a percentage
			if(go==1)
				n=floor(Int,fact*n)
			end
			# routine to preserve earlier clusters
			id=save_clusters(glob,clusters)
			restore_clusters!(glob,clusters,id_last)
			id_Last=save_clusters(glob,clusters)
			restore_clusters!(glob,clusters,id_prev)
			id_last=save_clusters(glob,clusters)
			id_prev=id_best
			restore_clusters!(glob,clusters,id)
			id_best=save_clusters(glob,clusters)
		end
	end
	return final,ll_ti        
end



# used for calculating rand score
function clustnums(clusters,glob)
	clnums::Vector{Vector{Int64}} = [[] for x in clusters]
	for i = 1:length(clusters)
		c = clusters[i]
		for n in 1:glob.nrows
			if c.rows[n]
				push!(clnums[i],n)
			end
		end
	end
	return [Set(c) for c in clnums]
	#return [Set([sc.rows[n].rowind for n in 1:sc.nrows]) for sc in cluster]
	#FIXME
end

function choose(n,m)
	if n<m
		return 0.0
	else
		return exp(lgamma(n+1) - lgamma(m+1) -lgamma(n-m+1))
	end
end

function choose2(n)
	return n*(n-1)/2
end

# adjusted rand index of two clusters
function randscore(clust1::Vector{Set{Int64}},clust2::Vector{Set{Int64}})
	ntot = sum([length(c) for c in clust1])
	l1 = length(clust1)
	l2 = length(clust2)
	nmat = zeros(Float64,(l1,l2))
	for n in 1:l1
		for m in 1:l2
			nmat[n,m] = length(intersect(clust1[n],clust2[m]))
		end
	end
	avec = zeros(Float64,l2)
	bvec = zeros(Float64,l1)
	for n in 1:l1
		bvec[n] = sum(nmat[n,:])
	end
	for n in 1:l2
		avec[n] = sum(nmat[:,n])
	end
	index = sum([choose(x,2) for x in nmat])
	maxindex = 0.5*(sum([choose(a,2) for a in avec]) + sum([choose(b,2) for b in bvec]))
	expindex = (sum([choose(a,2) for a in avec])*sum([choose(b,2) for b in bvec]))/choose(ntot,2)
	return index/maxindex, (index-expindex)/(maxindex-expindex)
end

function print_params(glob::Params, criterion::String, filename::String, suffix::String)
	println("−"^50)
	println(" "^20 * "Parameters")
	println("−"^50)
	println("c (pseudocount)                       : ",glob.c)
	println("μ₀ (normal-gamma param)               : ",glob.μ₀)
	println("β₀ (normal-gamma param)               : ",glob.β₀)
	println("a₀ (normal-gamma param)               : ",glob.a₀)
	println("b₀ (normal-gamma param)               : ",glob.b₀)
	println("lrow_c (number of categorical columns): ",glob.lrow_c)
	#   println("lrow_n (number of numeric columns)    : ",glob.lrow_n)
	println("nrows (total number of rows)          : ",glob.nrows)
	println("maxnclust (max clusters, 0=no limit)  : ",glob.maxnclust)
	println("nclust (fixed #clusters, 0= not fixed): ",glob.nclust)
	if criterion=="B"
		println("model selection criterion             : BIC")
	elseif criterion=="H"
		println("model selection criterion             : Marginal likelihood (HMβ)")
		println("beta                                  : ", glob.beta)
		println("niter                                 : ", glob.niter)
	else
		println("model selection criterion             : Marginal likelihood (TI)")
		println("niter                                 : ", glob.niter)
	end
	println("")
	println("Input filename                        : ",filename)    
	println("Output filename                       : ",filename*suffix)    
	println("−"^50)    
end

function print_output(filename::String,clusters::Vector{Cluster},glob::Params)
	f = open(filename,"w")
	for n in 1:glob.nrows
		for c in 1:length(clusters)
			if clusters[c].rows[n]
				write(f,"$c\n")
				break
			end
		end
	end
	close(f)
end

function clust2labels(clusters::Vector{Cluster},glob::Params)
	labels = Int64[]
	for n in 1:glob.nrows
		for c in 1:length(clusters)
			if clusters[c].rows[n]
				push!(labels,c)
				break
			end
		end
	end
	return labels
end


