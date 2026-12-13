using System;
using System.Collections.Generic;
using System.Diagnostics;

static class SpeedTest
{
    public static void Run()
    {
        // Make 5000 fake words (small number, because the list search uses recursion)
        Random random = new Random(1);
        List<string> bigList = new List<string>();
        Trie bigTrie = new Trie();
        for (int i = 0; i < 5000; i++)
        {
            char[] letters = new char[random.Next(4, 9)];
            for (int j = 0; j < letters.Length; j++) letters[j] = (char)('a' + random.Next(26));
            string w = new string(letters);
            bigList.Add(w);
            bigTrie.Insert(w);
        }

        // 2000 searches with 3 starting letters each
        List<string> prefixes = new List<string>();
        for (int i = 0; i < 2000; i++)
            prefixes.Add(bigList[random.Next(bigList.Count)].Substring(0, 3));

        Stopwatch timer = Stopwatch.StartNew();
        foreach (string p in prefixes) Program.Suggest(bigList, p);
        timer.Stop();
        double listMs = timer.Elapsed.TotalMilliseconds;

        timer.Restart();
        foreach (string p in prefixes) bigTrie.Suggest(p);
        timer.Stop();
        double trieMs = timer.Elapsed.TotalMilliseconds;

        Console.WriteLine("5000 words, 2000 searches");
        Console.WriteLine($"List + recursion: {listMs:F1} ms");
        Console.WriteLine($"Trie:             {trieMs:F1} ms");
        if (trieMs > 0) Console.WriteLine($"Trie is about {listMs / trieMs:F1} times faster");
    }
}