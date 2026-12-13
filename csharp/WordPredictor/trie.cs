using System;
using System.Collections.Generic;

// A Trie where each node is ONE LETTER.
// Example: "he" -> "hell", "help", "hello", "helmet"
class TrieNode
{
    public Dictionary<char, TrieNode> Children = new Dictionary<char, TrieNode>();   // DICTIONARY
    public bool IsEnd = false;
}

class Trie
{
    private TrieNode root = new TrieNode();

    // Add one word, letter by letter
    public void Insert(string word)
    {
        TrieNode node = root;
        foreach (char c in word)
        {
            if (!node.Children.ContainsKey(c)) node.Children[c] = new TrieNode();
            node = node.Children[c];
        }
        node.IsEnd = true;
    }

    // Walk down with the typed letters, then collect all words below
    public List<string> Suggest(string prefix)
    {
        List<string> result = new List<string>();
        TrieNode node = root;
        foreach (char c in prefix)
        {
            if (!node.Children.TryGetValue(c, out TrieNode? next)) return result;   // no such path
            node = next;
        }
        Collect(node, prefix, result);
        return Program.MergeSort(result);   // reuse your merge sort
    }

    // RECURSION + DFS: visit every branch below this node
    private void Collect(TrieNode node, string current, List<string> result)
    {
        if (node.IsEnd) result.Add(current);
        foreach (var pair in node.Children)
            Collect(pair.Value, current + pair.Key, result);
    }
}

static class TrieDemo
{
    public static void Run(List<string> words)
    {
        Trie trie = new Trie();
        foreach (string w in words) trie.Insert(w);

        Console.WriteLine("Trie ready. Type first letters (like 'he'). Type 'q' to quit.");
        while (true)
        {
            Console.Write("Letters so far: ");
            string? input = Console.ReadLine();
            if (input == null || input.Trim().ToLower() == "q") break;
            input = input.Trim().ToLower();
            if (input == "") continue;

            List<string> found = trie.Suggest(input);
            Console.WriteLine(found.Count == 0 ? "  No suggestions." : "  Suggestions: " + string.Join(", ", found));
        }
    }
}