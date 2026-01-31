cl_weight_values=(0.02 0.03 0.04 0.05 0.06)
alpha_values=(0 0.01 0.02 0.03 0.04)
beta_values=(70 60 80 90)
mu_values=(0.05 0.1 0.08)
tau_values=(0.2)

mkdir -p grid_search_results_db

run_experiment() {
    local cl_weight="$1"
    local alpha="$2"
    local beta="$3"
    local mu="$4"
    local tau="$5"
    
    log_file="grid_search_results_db/cl_weight_${cl_weight}_alpha_${alpha}_beta_${beta}_mu_${mu}_tau_${tau}.log"
    
    # if [ -f "$log_file" ] && grep -q "early stopping" "$log_file"; then
    if [ -f "$log_file" ]; then
        echo "Skipping completed combination: cl_weight=${cl_weight}, alpha=${alpha}, beta=${beta}, mu=${mu}, tau=${tau}"
        return 0
    fi
    
    echo "Running: cl_weight=${cl_weight}, alpha=${alpha}, beta=${beta}, mu=${mu}, tau=${tau}"
    if [ -f "run_dcgl.py" ]; then
        python run_dcgl.py --cl_weight "$cl_weight" --alpha "$alpha" --beta "$beta" --mu "$mu" --tau "$tau" --dataset dbbook2014 > "$log_file" 2>&1
    else
        echo "Error: Python script not found run_dcgl.py" >&2
        return 1
    fi
    
    return 0
}
export -f run_experiment

generate_combinations() {
    for cl_weight in "${cl_weight_values[@]}"; do
        for alpha in "${alpha_values[@]}"; do
            for beta in "${beta_values[@]}"; do
                for mu in "${mu_values[@]}"; do
                    for tau in "${tau_values[@]}"; do
                        echo "$cl_weight $alpha $beta $mu $tau"
                    done
                done
            done
        done
    done
}

generate_combinations | xargs -I {} -n1 -P4 bash -c 'run_experiment $@' _ {}