import pandas as pd
import itertools
from collections import Counter
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
import warnings
import time

warnings.filterwarnings("ignore", category=RuntimeWarning) 

def extract_transactions(csv_path): 
    with open(csv_path, "r") as f: file_lines = [line.strip() for line in f.readlines() if line.strip()] #Ignores spaces, slashes in order to read efficiently

    #In order to select all the transactions, I am traversing the files to find the words "Transaction ID"
    transaction_beginning = next(i for i, line in enumerate(file_lines) if line.startswith("Transaction ID")) 
    file_transactions = file_lines[transaction_beginning + 1:] #Record each transaction as a line, the "+1" is for skipping the header
    
    #Now we convert the transaction lines to different elements that the program can access later on
    list_transactions = []
    for line in file_transactions:
        fields = line.split(",", 1)
        if len(fields) == 2:
            transaction_elements = fields[1].strip()
            items = [item.strip() for item in transaction_elements.split(",") if item.strip()]
            list_transactions.append(items)
    return list_transactions

#Using combinations with all elements, this method finds out the datasets that satisfy the support requirement
def brute_force_algorithm(list_transactions, minimum_support):
    total = len(list_transactions) 
    unique_items = sorted({item for t in list_transactions for item in t}) #Gets all the unique elements from transactions and sorts them in ascending order (in this case, alphabetic)
    frequent_itemsets = {}
    for reader in range(1, len(unique_items) + 1): #We start by k = 1 in combinations and then increase that number
        for combo in itertools.combinations(unique_items, reader): 
            combo_collect = set(combo) #This is basically the nCr done in previous line, storing all the combinations of nCr as a separate element
            partial = sum(1 for t in list_transactions if combo_collect.issubset(t)) #Finds all the transactions that the subset is a part of and adds the overall count
            support = partial / total
            if support >= minimum_support: frequent_itemsets[frozenset(combo)] = support #If calculated support of dataset more than minimum, add it to the frequent_itesmets
    return frequent_itemsets

#This method makes out datasets and maps it to other data points in order to determine confidence, and check if they satisfy the minimum confidence
def brute_force_confidence(frequent_itemsets, list_transactions, minimum_confidence):
    brute_force_rules = []
    total = len(list_transactions)

    frequent_items_dict = {itemset: frequent_itemsets[itemset] for itemset in frequent_itemsets}

    #Now we find out all the datasets where we can make rules and calculating confidence of, this helps us avoid single data rules
    for itemset in frequent_itemsets:
        if len(itemset) < 2: continue
        multiple_items = list(itemset)

        # Generate all possible non-empty proper subsets (antecedents)
        for reader in range(1, len(multiple_items)):
            for confident_element in itertools.combinations(multiple_items, reader):
                confident_element = frozenset(confident_element)
                confidence_on_element = itemset - confident_element
                if not confidence_on_element: continue #If there is no other element in the list apart from the element in the dataset, we dont bother to calculate the confidence

                supporting = frequent_items_dict[itemset] 
                supporting_confident_element = frequent_items_dict.get(confident_element, sum(1 for t in list_transactions if confident_element.issubset(t)) / total) 
                #We calculate the confidence of datasets with the general association rules
                confidence = supporting / supporting_confident_element

                if confidence >= minimum_confidence: brute_force_rules.append({"Element 1": set(confident_element), "Element 2": set(confidence_on_element), "support": round(supporting, 3), "confidence": round(confidence, 3)})
    return brute_force_rules

#This method prints out the datasets that satisfy the specified support and confidence requirement
def brute_force_print(brute_force_frequent, brute_force_rules, support, confidence):
    if brute_force_frequent:
        print("\nBrute Force frequent Itemsets (Minimum Support = ", support, ")\n")
        for dataset, support in brute_force_frequent.items():
            print(set(dataset), ":", round(support, 3))
    else: print("\nThere are no elements that match the frequency!\n")

    if brute_force_rules:
        print("\nBrute Force Association Rules (Minimum Confidence = ", confidence, ")\n")
        for reader in brute_force_rules: print(reader['Element 1'], " → ", reader['Element 2'], "confidence= ", round(reader['confidence'], 3), ")")
    else: print("\nThere are no rules present!\n")

#In order to find out the patterns using apriori and fp-tree, we have to first modify the data a bit
def apriori_fptree_algorithm(transaction_set, support, confidence):
    #Since Apriori and Fp-Tree require transactions in the true/false order, we are simply making each transaction in the order of whether the element is present or not 
    sort_transactions = sorted({item for t in transaction_set for item in t}) #Find out all the unique elements in the transactions and sort them
    marked_data = []
    for t in transaction_set:
        marked_data.append({item: (item in t) for item in sort_transactions}) 
    df = pd.DataFrame(marked_data)

    #Apriori Data Mining Algorithm's Support and Confidence Operations
    start_time = time.time()
    apriori_result = apriori(df, min_support=support, use_colnames=True)
    apriori_rules = association_rules(apriori_result, metric="confidence", min_threshold=confidence)
    apriori_time = time.time() - start_time
    apriori_printer(apriori_result, apriori_rules, support, confidence)
    print("\nApriori total time: ", round(apriori_time, 4), " seconds\n")
    
    #FP-tree Data Mining Algorithm's Support and Confidence Operations
    start_time = time.time()
    fptree_result = fpgrowth(df, min_support=support, use_colnames=True)
    fptree_rules = association_rules(fptree_result, metric="confidence", min_threshold=confidence)
    fptree_time = time.time() - start_time
    fptree_printer(fptree_result, fptree_rules, support, confidence)
    print(f"\nFP-Tree total time: ", round(fptree_time, 4), " seconds\n")

def apriori_printer(apriori_support, apriori_confidence, support, confidence):
    print("\nApriori Frequent Itemsets (Minimum Support = ", support, ")\n")
    print(apriori_support)

    print("\nApriori Association Rules (Minimum Confidence = ", confidence, ")\n")
    if not apriori_confidence.empty:
        for _, r in apriori_confidence.iterrows():
            Element_1 = set(r['antecedents'])
            Element_2 = set(r['consequents'])
            print(Element_1," -> ", Element_2," (confidence = ", round(r['confidence'], 3), ")")
    else: print("\nThere are no rules present!\n")

def fptree_printer(fptree_support, fptree_confidence, support, confidence):
    print("\nFP-Tree Frequent Itemsets (Minimum Support = ", support, ")\n")
    print(fptree_support)

    print("\nFP-Tree Association Rules (Minimum Confidence = ", confidence, ")\n")
    if not fptree_confidence.empty:
        for _, r in fptree_confidence.iterrows():
            Element_1 = set(r['antecedents'])
            Element_2 = set(r['consequents'])
            print(Element_1," -> ", Element_2," (confidence = ", round(r['confidence'], 3), ")")
    else: print("\nThere are no rules present!\n")

#After the user is done giving their input, call this function to commence the operations
def initiator (csv_file, support_requirement, confidence_requirement): 
    total_transactions = extract_transactions(csv_file)
    start_time = time.time()
    minimum_support_sets = brute_force_algorithm(total_transactions, support_requirement)
    minimum_rule_sets = brute_force_confidence(minimum_support_sets, total_transactions, confidence_requirement)
    brute_force_print(minimum_support_sets, minimum_rule_sets, support_requirement, confidence_requirement)
    brute_force_time = time.time() - start_time
    print("\nBrute Force total time: ", round(brute_force_time, 4), " seconds\n")
    apriori_fptree_algorithm(total_transactions, support_requirement, confidence_requirement)

#Taking Input from user in terms of numbers
print("Welcome to CS 634 Midterm Project!")
print("These are the types of databases that have transactions, and can be mined for rules:")
print("1. Amazon")
print("2. Best Buy")
print("3. K-Mart")
print("4. Nike")
print("5. Sample with Alphabets")

file_number = int(input("Enter a number between 1 and 5 in order to select a file to get transactional patterns from: "))
if(file_number < 1 or file_number > 5): print("Invalid number. Please enter between 1 and 5 only!")
else:
    support_requirement = float(input("Between 0 and 1, state the minimum support! "))
    if(support_requirement <= 0 or support_requirement > 1): print("Invalid number. Please enter a decimal number between 0 and 1!")
    else:
        confidence_requirement = float(input("Between 0 and 1, state the minimum confidence! "))
        if(confidence_requirement <= 0 or confidence_requirement > 1): print("Invalid number. Please enter a decimal number between 0 and 1!")
        else:
            if(file_number == 1): initiator("./csvfiles/amazon.csv", support_requirement, confidence_requirement)
            elif(file_number == 2): initiator("./csvfiles/bestbuy.csv", support_requirement, confidence_requirement)
            elif(file_number == 3): initiator("./csvfiles/kmart.csv", support_requirement, confidence_requirement)
            elif(file_number == 4): initiator("./csvfiles/nike.csv", support_requirement, confidence_requirement)
            else: initiator("./csvfiles/sample.csv", support_requirement, confidence_requirement)



