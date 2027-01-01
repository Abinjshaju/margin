-- Which documents of its library a key sees; 'library' marks those shared with every usual key.
ALTER TABLE api_keys
    ADD COLUMN access TEXT[] NOT NULL DEFAULT '{library}' CHECK (cardinality(access) > 0);
