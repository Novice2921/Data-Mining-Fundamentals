# 1. What does the report have?

This report goes through the setup of an environment that is able to run various data mining algorithms on given sets of data. These are the following algorithms that are going to be performed:
- Brute Force Algorithm: This algorithm is devised from scratch and dives deep into the logic of permutations and combinations.
- Apriori Algorithm: This algorithm is done using a package from Python Library
- FP-Tree Algorithm: This algorithm is done using a package from Python Library

# 2. How did I obtain the dataset?
The dataset was taken from given sample datasets in the Canvas Assignment Information, and every type of dataset that wasnt at least 20 transactions was made sure to be at least 20 transactions. All of them are deterministic and the program reads through these transactions in order to calculate the datasets that satisfy the user-required support and confidence. These are the following datasets that I used in the project:

Amazon
Bestbuy
K-Mart
Nike
Sample with alphabets

I wont show all the transactions as the report will get too big. However, each dataset looks like this:


Transaction ID, Transaction (<- Headers)
Trans1, Object1, Object2, Object3
Trans2, Object1, Object3, Object4
Trans3, Object3, Object4, Object5

This goes on for all the datasets.

Now, I said that I took the datasets from the sample dataset given in the Canvas Assignment Information. I put this all in Notepad, wrote them in the above format and saved them with the .csv extension (It was important to select the file to be saved as “All Files” so that the extension worked).

# 3. Brute Force Algorithm
Brute Force approach was done from scratch and the logic behind this algorithm is to find all the possible combinations of mapping elements with every quantity of elements per set. This quantity of element is called “k”, which is just an iterative variable that increases the quantity of mapped elements after every loop. The loops work as follows:

- k starts off as 1, this means that 1 element out of all the distinct elements in the dataset will be mapped to the rest of the elements. And this will be done for all of the elements.
- Second loop, k’s value increases to 2, this means 2 values from the set will be mapped to an element, and then all the possible conditions for those will be analyzed.
- This will go for k as 3, 4, 5 and eventually till the number of distinct elements in the dataset.

All of these combinations will be checked for the minimum support and confidence numbers that the user sends as input, and those which satisfy the values will be shown as the final output.

Lets say that the user decides that the minimum support should be 0.6 and minimum confidence shall be 0.5. The output will look like this:

Itemsets that satisfy the Minimum Support

{A}, {support = 0.7}
{A, B}, {support = 0.6}

Itemset Rules that satisfy the minimum confidence
{A} -> ({B}, {confidence = 0.6})

# 4. Apriori and FP-Tree Algorithm and Time Comparison
In order to implement the Apriori and FP-Tree algorithm, the mlxtend module of python was installed and imported in the program in order to access those programming modules. 

Now in terms of time taken, the FP-Tree is the fastest out of the three, and Apriori, despite being inefficient, is second, meanwhile the Brute Force is only as fast as the other two when the total number of transactions is less. 

Here’s a case of all the three methods' execution time with the input values.

Dataset Selection Value: 1 (Amazon)
Minimum Support: 0.1
Minimum Confidence: 0.1

Brute Force Algorithm: 0.0094 seconds
Apriori Algorithm: 0.0375 seconds
FP-Tree Algorithm: 0.0208 seconds

This above time period varies for the same input values in the same environment. I just picked one of the time samples, but overall the theme is the same. Brute Force works well with lesser transactions, Apriori can get tedious but generally, better than Brute Force (the reason it took more time in my example is because it still eliminates sets that dont satisfy the minimum input values, and for smaller data, this adds up time. Though for larger sets of data, this will prove to be much more helpful) and FP-Tree is significantly faster than Apriori and will be the most efficient method with a large amount of data. Its still the most efficient algorithm regardless of size as the difference in time compared to Brute Force is really low to consider the latter as more efficient.

# 5. Multiple Parameters
The user is going to give 3 different values in order to get the program started: The Dataset Value, the minimum support and minimum confidence. These are the range of values the user is able to select:
- Dataset value: Between 1 and 5 (0 or lesser and 6 or more dont work, and the program gets terminated)
- Minimum support: Between 0.1 and 1.0 (The reason I didnt consider 0 is because that will imply empty datasets, which anyways will come if no rules are generated with other values)
- Minimum confidence: Between 0.1 and 1.0 (Same reason as minimum support)

Example input
Dataset Value: 1, Minimum support: 0.3, Minimum confidence: 0.5
Dataset Value: 2, Minimum support: 0.45, Minimum confidence: 0.73

# 6. How to run the program?
Once the repository has been cloned and python environment has been setup, follow these steps to run the program:
    
    cd Apriori_FP
    python3 bf_apriori_fp.py

Once the second line is run, the program will ask you for an input like this:

    These are the types of databases that have transactions, and can be mined for rules:
    1. Amazon
    2. Best Buy
    3. K-Mart
    4. Nike
    5. Sample with Alphabets
    Enter a number between 1 and 5 in order to select a file to get transactional patterns from: 

All you need to do is choose a number between 1 and 5, meaning you choose from the above dataset, and then give a support and confident number between 0 and 1 (example: 0.4, 0.5, 0.7), that will serve as criteria for the rules datasets have to satisfy from all the algorithm methods. The program will give you the final output in the form of sets having the mapping of elements and their support and confidence. This will be segregated by the algorithm done and every method will have their final time taken to complete their tasks.

Once you run the program, you will see an output similar to either of the screenshots in the `screenshots/` folder depending on the dataset you selected.

# 7. Conclusion
While all these methods will be completed at a really quick time since there are only 20 transactions to go through, as you relax on the minimum support and confidence, the difference in time completion starts to become visible. The Brute Force method takes the most time out of the 3 algorithm methods, and will prove to be very inefficient with a lot more transactions and more combinations of mapped elements.Apriori and FP-Tree on the other hand, are significantly more efficient than Brute Force, even though for the amount of dataset that I have, their timings are really close. Out of the three, the most efficient method is the FP-Tree which makes it perfect for a really large amount of transactions and mapped elements.
