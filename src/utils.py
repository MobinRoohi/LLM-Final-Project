def print_report(name, report):
    print(f"\n=== {name} ===")
    print(f"Total: {report['total']}")
    print(f"Coverage (decided rate): {report['coverage']:.3f}")
    print(f"Undecided: {report['undecided']}")
    print(f"Accuracy (decided only): {report['accuracy_decided']:.3f}")
    print(f"Accuracy (undecided counted wrong): {report['accuracy_with_undecided_wrong']:.3f}")
    print(f"Precision: {report['precision']:.3f}")
    print(f"Recall: {report['recall']:.3f}")
    print(f"F1: {report['f1']:.3f}")
    print("Confusion Matrix [rows=true 0/1, cols=pred 0/1]:")
    print(report['confusion_matrix'])

def print_judge_results(results):

    mapping = {0: "FIRST", 1: "SECOND", 2: "NONE DETECTED"}
    
    total = len(results)
    counts = {0: 0, 1: 0, 2: 0}
    for r in results:
        counts[r] = counts.get(r, 0) + 1

    print("=== Judge Results Summary ===")
    print(f"Total cases: {total}")
    for key in [0, 1, 2]:
        print(f"{mapping[key]}: {counts[key]} ({counts[key]/total:.1%})")