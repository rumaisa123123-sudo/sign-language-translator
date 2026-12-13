using System;
using System.Collections.Generic;
using System.IO;

// Trie where each node is a WORD (not a letter): how -> you
class PhraseNode
{
    public Dictionary<string, PhraseNode> Children = new Dictionary<string, PhraseNode>();  // DICTIONARY
    public bool IsEnd = false;
}

class PhraseTrie
{
    private PhraseNode root = new PhraseNode();

    public void Insert(string phrase)
    {
        PhraseNode node = root;
        foreach (string w in phrase.ToLower().Split(' ', StringSplitOptions.RemoveEmptyEntries))
        {
            if (!node.Children.ContainsKey(w)) node.Children[w] = new PhraseNode();
            node = node.Children[w];
        }
        node.IsEnd = true;
    }

    // Walk down with the words signed so far, then DFS to collect all phrases below
    public List<string> Suggest(List<string> wordsSoFar)
    {
        List<string> result = new List<string>();
        PhraseNode node = root;
        foreach (string w in wordsSoFar)
        {
            if (!node.Children.TryGetValue(w, out PhraseNode? next)) return result;
            node = next;
        }
        Collect(node, string.Join(" ", wordsSoFar), result);
        return result;
    }

    // RECURSION + DFS
    private void Collect(PhraseNode node, string current, List<string> result)
    {
        if (node.IsEnd) result.Add(current);
        foreach (var pair in node.Children)
            Collect(pair.Value, current == "" ? pair.Key : current + " " + pair.Key, result);
    }
}

static class PhraseDemo
{
    public static void Run()
    {
        string? path = null;
        DirectoryInfo? folder = new DirectoryInfo(AppContext.BaseDirectory);
        while (folder != null && path == null)
        {
            string p = Path.Combine(folder.FullName, "shared", "phrases.txt");
            if (File.Exists(p)) path = p;
            folder = folder.Parent;
        }
        if (path == null) { Console.WriteLine("Could not find shared/phrases.txt"); return; }

        PhraseTrie trie = new PhraseTrie();
        foreach (string line in File.ReadAllLines(path))
            if (line.Trim() != "") trie.Insert(line.Trim());

        Console.WriteLine("Type words signed so far (like: how). Type 'q' to quit.");
        while (true)
        {
            Console.Write("Words: ");
            string? input = Console.ReadLine();
            if (input == null || input.Trim().ToLower() == "q") break;
            List<string> words = new List<string>(
                input.Trim().ToLower().Split(' ', StringSplitOptions.RemoveEmptyEntries));
            List<string> found = trie.Suggest(words);
            Console.WriteLine(found.Count == 0 ? "  No phrase." : "  " + string.Join("\n  ", found));
        }
    }
}